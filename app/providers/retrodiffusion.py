"""Official RetroDiffusion V2 image-to-pixel adapter for the shared Beta chain.

Protocol: https://github.com/Retro-Diffusion/api-examples (V2 async contract).
No legacy pet/vision pipeline, account probing, automatic resubmit or hosted output.
"""
from __future__ import annotations

import base64
from dataclasses import replace
import io
import json
import math
import re
import time

import requests
from PIL import Image

from app.beta_images import normalize_image, normalize_pattern_source
from app.beta_styles import style_prompt, validate_style_route
from app.beta_prompts import SUBJECT_ISOLATION_RECIPE, subject_isolation, subject_mode
from app.errors import NonRetryableError
from app.providers.base import ImageProvider, ProviderCapabilities, ProviderJob
from app.task_deadline import remaining_budget_seconds


class RetroDiffusionProvider(ImageProvider):
    OFFICIAL_BASE = "https://api.retrodiffusion.ai/v2"
    REMOTE_MODEL = "rd_pro__pixelate"
    REMOTE_MODELS = {"rd-pro-pixelate": "rd_pro__pixelate", "rd-plus-retro": "rd_plus__retro"}
    TEMP_BETA_PROFILE = "TEMP_EXTERNAL_API_BETA_V1"
    # Conservative request envelope carried over from the existing Retro adapter.
    MAX_REQUEST_BYTES = 850 * 1024
    CAPABILITIES = ProviderCapabilities(
        image_to_image=True,
        reference_image_generation=True,
        execution_mode="ASYNCHRONOUS",
    )

    @classmethod
    def _validate_route(cls, model, provider):
        if not provider.enabled or not model.enabled:
            raise NonRetryableError("PROVIDER_DISABLED")
        if (provider.base_url or cls.OFFICIAL_BASE).rstrip("/") != cls.OFFICIAL_BASE:
            raise NonRetryableError("PROVIDER_REJECTED")
        if not str(provider.api_key or "").strip():
            raise NonRetryableError("PROVIDER_AUTH_FAILED")
        remote_model = model.extra.get("remote_model") or model.req_key or cls.REMOTE_MODEL
        if (model.provider != provider.name or cls.REMOTE_MODELS.get(model.key) != remote_model
                or (model.req_key and model.req_key != remote_model)):
            raise NonRetryableError("ROUTE_MISMATCH")
        dimensions = tuple(model.extra.get(key, 256) for key in ("width", "height"))
        if any(type(value) is not int or not 64 <= value <= 256 for value in dimensions):
            raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")
        return dimensions

    @staticmethod
    def _timeout(value):
        try:
            result = float(value)
        except (ValueError, TypeError):
            raise NonRetryableError("PROVIDER_UNAVAILABLE") from None
        if not math.isfinite(result) or result <= 0:
            raise NonRetryableError("PROVIDER_UNAVAILABLE")
        return min(300.0, result)

    @staticmethod
    def _task_id(value):
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
            raise NonRetryableError("PROVIDER_FAILED")
        return value

    def _request_json(self, method, path, provider, budget, *, payload=None, deadline_epoch=None):
        budget = min(30.0, self._timeout(budget), remaining_budget_seconds(deadline_epoch))
        submitted = method == "post"
        limit = 65536 if submitted else self._download_config.max_bytes * 2 + 4096
        connect = min(10.0, max(0.001, budget / 2.0))
        read = max(0.001, budget - connect)
        session = requests.Session()
        session.trust_env = False
        response = None
        started = time.monotonic()
        try:
            kwargs = {
                "headers": {"X-RD-Token": provider.api_key, "Content-Type": "application/json"},
                "timeout": (connect, read),
                "allow_redirects": False,
                "stream": True,
            }
            if submitted:
                kwargs["json"] = payload
            response = getattr(session, method)(self.OFFICIAL_BASE + path, **kwargs)
            if response.status_code in {401, 403}:
                raise NonRetryableError("PROVIDER_AUTH_FAILED")
            if response.status_code == 429:
                raise NonRetryableError("PROVIDER_RATE_LIMITED")
            if response.status_code >= 500 or response.status_code == 408:
                raise NonRetryableError("PROVIDER_SUBMIT_UNCERTAIN" if submitted else "PROVIDER_UNAVAILABLE")
            if response.status_code not in ({200, 201, 202} if submitted else {200}):
                raise NonRetryableError("PROVIDER_REJECTED")
            data = bytearray()
            for chunk in response.iter_content(65536):
                remaining_budget_seconds(deadline_epoch)
                if time.monotonic() - started >= budget:
                    raise NonRetryableError("PROVIDER_SUBMIT_UNCERTAIN" if submitted else "PROVIDER_TIMEOUT")
                if chunk:
                    data.extend(chunk)
                if len(data) > limit:
                    raise NonRetryableError("PROVIDER_SUBMIT_UNCERTAIN" if submitted else "IMAGE_TOO_LARGE")
            remaining_budget_seconds(deadline_epoch)
            if time.monotonic() - started >= budget:
                raise NonRetryableError("PROVIDER_SUBMIT_UNCERTAIN" if submitted else "PROVIDER_TIMEOUT")
            body = json.loads(data)
            if not isinstance(body, dict):
                raise ValueError("invalid response shape")
            return body
        except requests.Timeout:
            raise NonRetryableError("PROVIDER_SUBMIT_UNCERTAIN" if submitted else "PROVIDER_TIMEOUT") from None
        except requests.RequestException:
            # A lost accepted response is billable. The durable shared ledger
            # terminalizes this task; never issue a second POST automatically.
            raise NonRetryableError("PROVIDER_SUBMIT_UNCERTAIN" if submitted else "PROVIDER_UNAVAILABLE") from None
        except (ValueError, TypeError, UnicodeError):
            raise NonRetryableError("PROVIDER_SUBMIT_UNCERTAIN" if submitted else "PROVIDER_FAILED") from None
        finally:
            if response is not None:
                response.close()
            session.close()

    def submit(self, message, model, provider, *, source_bytes=None, deadline_epoch=None):
        width, height = self._validate_route(model, provider)
        if message.pipelineProfile != self.TEMP_BETA_PROFILE or subject_mode(message) not in {"auto", "person", "cat", "dog"}:
            raise NonRetryableError("ROUTE_MISMATCH")
        validate_style_route(message, model, provider)
        if any(str(value or "").strip() for value in (message.userPrompt, message.promptTemplate, message.negativePromptTemplate)):
            raise NonRetryableError("ROUTE_MISMATCH")
        if not source_bytes:
            raise NonRetryableError("SOURCE_REQUIRED")
        if deadline_epoch is None:
            raise NonRetryableError("TASK_DEADLINE_INVALID")
        remaining_budget_seconds(deadline_epoch)
        self.validate_request_capabilities(message, model, provider, source_present=True)
        output_metadata = {}
        # RGB, EXIF transpose, no crop or mask tuning. A bounded source thumbnail
        # avoids the request-size failures already observed by the legacy adapter.
        for dimension in (512, 448, 384):
            cfg = replace(self._download_config, max_dimension=min(dimension, self._download_config.max_dimension))
            source = normalize_image(bytes(source_bytes), cfg)
            if message.patternSizingMode in {"AUTO_DETAIL_V1", "AUTO_CRAFT_V2", "AUTO_CONTINUOUS_V3"}:
                with Image.open(io.BytesIO(source)) as source_image:
                    source_width, source_height = source_image.size
                # Both current styles accept this conservative 64..256 range.
                # Refuse unsupported panoramas before POST; never pad or crop.
                if max(source_width, source_height) > 4 * min(source_width, source_height):
                    raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")
                scale = 256 / max(source_width, source_height)
                width, height = round(source_width * scale), round(source_height * scale)
                output_metadata = {"output_dimensions": [width, height]}
            payload = {
                "prompt": style_prompt(message),
                "prompt_style": self.REMOTE_MODELS[model.key],
                "width": width,
                "height": height,
                "num_images": 1,
                "input_image": base64.b64encode(source).decode("ascii"),
                "upscale_output_factor": 1,
                # Use the official default prompt expansion behavior. This is
                # protocol alignment, not proof that the failed fidelity case is fixed.
                "upload_outputs": False,
            }
            if subject_isolation(message):
                payload["remove_bg"] = True
                output_metadata["generation_recipe_version"] = SUBJECT_ISOLATION_RECIPE
            if len(json.dumps(payload).encode("utf-8")) <= self.MAX_REQUEST_BYTES:
                break
        else:
            raise NonRetryableError("IMAGE_TOO_LARGE")
        body = self._request_json(
            "post", "/inferences", provider, model.extra.get("timeout_seconds", 300),
            payload=payload, deadline_epoch=deadline_epoch,
        )
        try:
            task_id = self._task_id(body.get("task_id"))
            if body.get("status") != "accepted":
                raise NonRetryableError("PROVIDER_FAILED")
        except NonRetryableError:
            raise NonRetryableError("PROVIDER_SUBMIT_UNCERTAIN") from None
        return ProviderJob(task_id, status="PENDING", extra=output_metadata)

    def query(self, job, model, provider, *, timeout_seconds=None):
        dimensions = self._validate_route(model, provider)
        recipe = job.extra.get("generation_recipe_version")
        if recipe is not None and recipe != SUBJECT_ISOLATION_RECIPE:
            raise NonRetryableError("PROVIDER_FAILED")
        if "output_dimensions" in job.extra:
            requested = job.extra["output_dimensions"]
            if (not isinstance(requested, list) or len(requested) != 2
                    or any(type(value) is not int or not 64 <= value <= 256 for value in requested)
                    or max(requested) != 256):
                raise NonRetryableError("PROVIDER_FAILED")
            dimensions = tuple(requested)
        task_id = self._task_id(job.id)
        if job.status not in {"PENDING", "RUNNING"}:
            return job
        query_deadline = time.time() + self._timeout(30 if timeout_seconds is None else timeout_seconds)
        body = self._request_json(
            "get", f"/inferences/tasks/{task_id}", provider,
            30 if timeout_seconds is None else timeout_seconds,
            deadline_epoch=query_deadline,
        )
        status = body.get("status")
        if not isinstance(status, str) or ("task_id" in body and body["task_id"] != task_id):
            raise NonRetryableError("PROVIDER_FAILED")
        if status in {"accepted", "pending", "running"}:
            return ProviderJob(task_id, status="RUNNING" if status == "running" else "PENDING", extra=dict(job.extra))
        if status == "failed":
            # Do not retain the upstream error, which may contain user material.
            return ProviderJob(task_id, status="FAILED", extra=dict(job.extra))
        if status != "succeeded":
            raise NonRetryableError("PROVIDER_FAILED")
        result = body.get("result")
        images = result.get("base64_images") if isinstance(result, dict) else None
        if not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], str):
            raise NonRetryableError("PROVIDER_EMPTY_RESULT")
        try:
            raw = base64.b64decode(images[0], validate=True)
        except (ValueError, TypeError):
            raise NonRetryableError("IMAGE_INVALID") from None
        if len(raw) > self._download_config.max_bytes:
            raise NonRetryableError("IMAGE_TOO_LARGE")
        try:
            with Image.open(io.BytesIO(raw)) as image:
                if image.format != "PNG" or image.size != dimensions or getattr(image, "n_frames", 1) != 1:
                    raise NonRetryableError("IMAGE_INVALID")
                if recipe == SUBJECT_ISOLATION_RECIPE:
                    low_alpha, high_alpha = image.convert("RGBA").getchannel("A").getextrema()
                    # Match Java's alpha < 128 empty-cell threshold: require
                    # both a transparent background and a visible subject.
                    if low_alpha >= 128 or high_alpha < 128:
                        raise NonRetryableError("IMAGE_INVALID")
            normalized = normalize_pattern_source(raw, self._download_config)
        except NonRetryableError:
            raise
        except Exception:
            raise NonRetryableError("IMAGE_INVALID") from None
        remaining_budget_seconds(query_deadline)
        return ProviderJob(task_id, status="SUCCEEDED", image=normalized, extra=dict(job.extra))

    def fetch_result(self, job, model, provider, *, deadline_epoch=None):
        self._validate_route(model, provider)
        if job.status != "SUCCEEDED":
            raise NonRetryableError("PROVIDER_FAILED")
        return super().fetch_result(job, model, provider, deadline_epoch=deadline_epoch)

    def generate(self, message, model, provider):
        raise NonRetryableError("SOURCE_REQUIRED")

    def estimate_cost(self, model, provider):
        default_cost = 0.06 if model.key == "rd-plus-retro" else 0.18
        configured = replace(model, extra={"estimated_cost": default_cost, "currency": "USD", **model.extra})
        estimate = super().estimate_cost(configured, provider)
        if estimate["currency"] != "USD":
            raise NonRetryableError("PROVIDER_UNAVAILABLE")
        return estimate

    def health_check(self, provider):
        result = super().health_check(provider)
        result["officialEndpoint"] = (provider.base_url or self.OFFICIAL_BASE).rstrip("/") == self.OFFICIAL_BASE
        result["configured"] = result["configured"] and result["officialEndpoint"]
        return result
