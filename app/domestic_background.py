"""Optional official COS CI matting, inside the existing durable Beta claim.

This client never enables CI or changes permissions. The server must freeze the
recipe in the task; the worker capability switch alone cannot rewrite old jobs.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import hashlib
import hmac
import io
import logging
import math
import re
import time
from urllib.parse import quote

import requests
from PIL import Image

from app.beta_images import normalize_pattern_source, validate_image_url
from app.seedream_routes import SEEDREAM_ROUTES
from app.errors import ConfigError, NonRetryableError
from app.task_deadline import remaining_budget_seconds

logger = logging.getLogger(__name__)
RECIPE = "COS_CI_MATTING_V1"
_TASK = re.compile(r"[A-Za-z0-9_-]{1,100}")
_BUCKET = re.compile(r"[a-z0-9][a-z0-9-]{0,62}-[0-9]{5,20}")


def validate_settings(config):
    service, storage = config.service, config.storage
    if not service.temp_beta_background_removal_enabled:
        return
    if (storage.region != "ap-guangzhou" or not _BUCKET.fullmatch(storage.bucket)
            or not storage.access_key or not storage.secret_key):
        raise ConfigError("domestic matting requires the configured Guangzhou COS bucket and server credentials")
    host = f"{storage.bucket}.cos.{storage.region}.myqcloud.com"
    if storage.endpoint.rstrip("/") not in {f"https://cos.{storage.region}.myqcloud.com", f"https://{host}"}:
        raise ConfigError("domestic matting requires the exact official COS endpoint")
    timeout = service.temp_beta_background_removal_timeout_seconds
    if isinstance(timeout, bool) or not math.isfinite(timeout) or not 1 <= timeout <= 30:
        raise ConfigError("domestic matting timeout must be 1..30 seconds")
    try:
        cost = Decimal(str(service.temp_beta_background_removal_cost_cny))
        if not cost.is_finite() or not Decimal("0.02") <= cost <= Decimal("1"):
            raise ValueError()
    except (InvalidOperation, ValueError, TypeError):
        raise ConfigError("domestic matting requires a verified CNY budget of 0.02..1") from None


def prepare_background_removal(message, config, provider):
    if message.backgroundRemovalRecipe is None:
        if message.workflowCostLimitCnyMicros is not None:
            raise NonRetryableError("ROUTE_MISMATCH")
        return None
    if (message.backgroundRemovalRecipe != RECIPE or provider.type != "seedream"
            or message.styleKey != "cartoon" or message.modelKey not in SEEDREAM_ROUTES
            or message.generationRecipeVersion != "SUBJECT_ISOLATION_V1"
            or message.patternSizingMode != "AUTO_CONTINUOUS_V3"
            or message.workflowCostLimitCnyMicros is None):
        raise NonRetryableError("ROUTE_MISMATCH")
    if not config.service.temp_beta_background_removal_enabled:
        raise NonRetryableError("PROVIDER_DISABLED")
    validate_settings(config)
    return CosMatting(config)


class CosMatting:
    def __init__(self, config):
        validate_settings(config)
        if not config.service.temp_beta_background_removal_enabled:
            raise NonRetryableError("PROVIDER_DISABLED")
        self._storage = config.storage
        self._download = config.download
        self._timeout = config.service.temp_beta_background_removal_timeout_seconds
        self._cost = Decimal(str(config.service.temp_beta_background_removal_cost_cny))
        self._host = f"{config.storage.bucket}.cos.ap-guangzhou.myqcloud.com"

    def include_in_budget(self, generation_estimate, limit_cny_micros):
        """Freeze a total workflow estimate; neither component is an invoice."""
        try:
            if generation_estimate.get("currency") != "CNY":
                raise ValueError()
            raw = generation_estimate.get("amount")
            if raw is None or isinstance(raw, bool):
                raise ValueError()
            amount = Decimal(str(raw))
            if not amount.is_finite() or amount < 0:
                raise ValueError()
            total = amount + self._cost
            if (isinstance(limit_cny_micros, bool) or not isinstance(limit_cny_micros, int)
                    or not 1 <= limit_cny_micros <= 10_000_000_000
                    or total * 1_000_000 > limit_cny_micros):
                raise ValueError()
            return {"amount": total, "currency": "CNY"}
        except (InvalidOperation, ValueError, TypeError):
            raise NonRetryableError("PROVIDER_UNAVAILABLE") from None

    def _headers(self, path, params):
        # Official COS HMAC-SHA1 protocol. No arbitrary method, host or URL input.
        encoded = {quote(k, safe="-_.~").lower(): quote(v, safe="-_.~") for k, v in params.items()}
        canonical = ("get\n" + path + "\n"
                     + "&".join(k + "=" + encoded[k] for k in sorted(encoded))
                     + "\nhost=" + quote(self._host, safe="-_.~") + "\n")
        now = int(time.time())
        sign_time = f"{now - 60};{now + 120}"
        key = hmac.new(self._storage.secret_key.encode(), sign_time.encode(), hashlib.sha1).hexdigest()
        to_sign = "sha1\n" + sign_time + "\n" + hashlib.sha1(canonical.encode()).hexdigest() + "\n"
        signature = hmac.new(key.encode(), to_sign.encode(), hashlib.sha1).hexdigest()
        auth = ("q-sign-algorithm=sha1&q-ak=" + self._storage.access_key
                + "&q-sign-time=" + sign_time + "&q-key-time=" + sign_time
                + "&q-header-list=host&q-url-param-list=" + ";".join(sorted(encoded))
                + "&q-signature=" + signature)
        return {"Host": self._host, "Authorization": auth}

    def process(self, task_id, source_key, source_bytes, *, deadline_epoch):
        if not _TASK.fullmatch(task_id) or source_key != f"temp-ai-output/{task_id}/pattern-source.png":
            raise NonRetryableError("PATTERN_SOURCE_KEY_INVALID")
        # Validate and orient the expected source before any paid processing.
        source = normalize_pattern_source(source_bytes, self._download)
        with Image.open(io.BytesIO(source)) as im:
            expected_size = im.size
            low, high = im.getchannel("A").getextrema()
        operation_budget = min(self._timeout, remaining_budget_seconds(deadline_epoch))
        started = time.monotonic()
        if high < 128:
            # No visible beads can be compiled from this source. Do not pay to
            # process an empty image or replace it with a different subject.
            raise NonRetryableError("IMAGE_INVALID")
        if low < 128:
            # Preserve provider-supplied alpha, including white foreground.
            # Alpha validity is not a claim that the visual result passed QA.
            logger.info("beta background taskId=%s processor=%s action=SKIPPED_EXISTING_ALPHA success=True durationMs=%s estimatedCost=0 currency=CNY",
                        task_id, RECIPE, max(0, int((time.monotonic() - started) * 1000)))
            return source
        path = "/" + source_key
        url = "https://" + self._host + path
        validate_image_url(url, [self._host])
        remaining_budget_seconds(deadline_epoch)
        remaining = operation_budget - (time.monotonic() - started)
        if remaining <= 0:
            raise NonRetryableError("PROVIDER_TIMEOUT")
        params = {"ci-process": "AIPicMatting", "center-layout": "0"}
        session = requests.Session()
        session.trust_env = False
        success = False
        restored_pixels = 0
        try:
            # One processing GET only. A network ambiguity never resubmits;
            # BetaLedger owns terminal replay and releases failed task credits.
            with session.get(url, params=params, headers=self._headers(path, params),
                             timeout=(min(5.0, remaining / 2), remaining - min(5.0, remaining / 2)),
                             allow_redirects=False, stream=True) as response:
                if response.status_code in (401, 403):
                    raise NonRetryableError("PROVIDER_AUTH_FAILED")
                if response.status_code == 429:
                    raise NonRetryableError("PROVIDER_RATE_LIMITED")
                if response.status_code != 200:
                    raise NonRetryableError("PROVIDER_UNAVAILABLE")
                size = int(response.headers.get("Content-Length", "0"))
                if size < 0 or size > self._download.max_bytes:
                    raise NonRetryableError("IMAGE_TOO_LARGE")
                data = bytearray()
                for chunk in response.iter_content(65536):
                    remaining_budget_seconds(deadline_epoch)
                    if time.monotonic() - started >= operation_budget:
                        raise NonRetryableError("PROVIDER_TIMEOUT")
                    data.extend(chunk)
                    if len(data) > self._download.max_bytes:
                        raise NonRetryableError("IMAGE_TOO_LARGE")
            remaining_budget_seconds(deadline_epoch)
            if time.monotonic() - started >= operation_budget:
                raise NonRetryableError("PROVIDER_TIMEOUT")
            result = self._validate_result(bytes(data), expected_size)
            result, restored_pixels = self._preserve_supported_foreground(source, result)
            remaining_budget_seconds(deadline_epoch)
            if time.monotonic() - started >= operation_budget:
                raise NonRetryableError("PROVIDER_TIMEOUT")
            success = True
            return result
        except requests.Timeout:
            raise NonRetryableError("PROVIDER_TIMEOUT") from None
        except (requests.RequestException, TypeError, ValueError):
            # Request exceptions can contain a signed URL, auth headers or body.
            raise NonRetryableError("PROVIDER_UNAVAILABLE") from None
        finally:
            session.close()
            logger.info("beta background taskId=%s processor=%s action=REQUESTED success=%s durationMs=%s estimatedCost=%s currency=CNY restoredPixels=%s",
                        task_id, RECIPE, success, max(0, int((time.monotonic() - started) * 1000)), self._cost, restored_pixels)

    def _preserve_supported_foreground(self, source, result):
        """Repair large CI erasures on the recipe's isolated white canvas.

        CI can mistake a grey garment for the white background. Restore only
        contrasting source components that overlap confident CI foreground.
        This adds alpha; it never erases white subjects, fills white holes or
        restores an entirely unsupported component. Leave normal small edge
        differences, and images without verified white background, unchanged.
        """
        import cv2
        import numpy as np

        with Image.open(io.BytesIO(source)) as original:
            rgb = np.array(original.convert("RGB"))
        with Image.open(io.BytesIO(result)) as processed:
            rgba = np.array(processed.convert("RGBA"))
        alpha = rgba[:, :, 3]
        contrast = 255 - rgb.min(axis=2)
        erased = (contrast > 32) & (alpha < 128)
        if np.count_nonzero(erased) < max(64, alpha.size * 0.01):
            return result, 0
        border = np.concatenate((contrast[0], contrast[-1], contrast[:, 0], contrast[:, -1]))
        if (np.count_nonzero(border <= 8) < border.size * 0.25
                or np.count_nonzero((contrast <= 8) & (alpha < 128)) < alpha.size * 0.05):
            return result, 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (contrast > 32).astype(np.uint8), connectivity=8)
        support = np.bincount(labels[alpha >= 224], minlength=count)
        keep = support >= np.maximum(16, stats[:, cv2.CC_STAT_AREA] * 0.02)
        keep[0] = False
        recover = keep[labels] & (alpha < 255)
        restored = int(np.count_nonzero(recover & (alpha < 128)))
        if not restored:
            return result, 0
        rgba[recover, :3] = rgb[recover]
        rgba[recover, 3] = 255
        output = io.BytesIO()
        Image.fromarray(rgba).save(output, "PNG")
        return normalize_pattern_source(output.getvalue(), self._download), restored

    def _validate_result(self, data, expected_size):
        if not data or len(data) > self._download.max_bytes:
            raise NonRetryableError("IMAGE_TOO_LARGE")
        try:
            with Image.open(io.BytesIO(data)) as im:
                if im.format != "PNG" or getattr(im, "n_frames", 1) != 1 or im.size != expected_size:
                    raise NonRetryableError("IMAGE_INVALID")
                rgba = im.convert("RGBA")
                low, high = rgba.getchannel("A").getextrema()
                # Opaque white can be a hat, eye, cup or other subject.
                # Validation must not erase it based on RGB brightness.
                if low >= 128 or high < 128:
                    raise NonRetryableError("IMAGE_INVALID")
            return normalize_pattern_source(data, self._download)
        except NonRetryableError:
            raise
        except Exception:
            raise NonRetryableError("IMAGE_INVALID") from None
