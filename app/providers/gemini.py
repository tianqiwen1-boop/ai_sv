"""Google's official generateContent image edit API. No gateways or URL-key auth."""
from __future__ import annotations

import base64
import math
import os
import re
import json
import time

import requests

from app.beta_images import normalize_pattern_source
from app.errors import NonRetryableError
from app.providers.base import ImageProvider, ProviderCapabilities, ProviderJob
from app.task_deadline import remaining_budget_seconds


class GeminiProvider(ImageProvider):
    OFFICIAL_BASE = "https://generativelanguage.googleapis.com/v1beta"
    CAPABILITIES = ProviderCapabilities(
        image_to_image=True,
        reference_image_generation=True,
        execution_mode="SYNCHRONOUS",
        aspect_ratio=True,
        negative_prompt=True,
        supported_aspect_ratios=(
            "1:1",
            "2:3",
            "3:2",
            "3:4",
            "4:3",
            "4:5",
            "5:4",
            "9:16",
            "16:9",
            "21:9",
        ),
    )

    def submit(self, message, model, provider, *, source_bytes=None, deadline_epoch=None):
        if not source_bytes:
            raise NonRetryableError("SOURCE_REQUIRED")
        if (provider.base_url or self.OFFICIAL_BASE).rstrip("/") != self.OFFICIAL_BASE:
            raise NonRetryableError("PROVIDER_REJECTED")
        if not provider.api_key:
            raise NonRetryableError("PROVIDER_AUTH_FAILED")
        # Eligibility includes paid project, supported end-user regions and age 18+.
        # A foreign server alone cannot establish eligibility for mainland end users.
        if os.environ.get("GEMINI_ELIGIBILITY_CONFIRMED", "false").lower() != "true":
            raise NonRetryableError("PROVIDER_REJECTED")
        remote_model = model.req_key or "gemini-2.5-flash-image"
        if not re.fullmatch(r"[a-zA-Z0-9._-]+", remote_model):
            raise NonRetryableError("PROVIDER_REJECTED")
        from app.beta_prompts import mode_prompt
        from app.prompt import append_negative_prompt, build_negative_prompt
        prompt = append_negative_prompt(
            mode_prompt(message.mode),
            build_negative_prompt(message.negativePromptTemplate),
        )
        generation_config = {"responseModalities": ["TEXT", "IMAGE"]}
        aspect_ratio = str(message.aspectRatio or model.extra.get("aspect_ratio") or "").strip()
        if aspect_ratio:
            if aspect_ratio not in self.CAPABILITIES.supported_aspect_ratios:
                raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")
            generation_config["imageConfig"] = {"aspectRatio": aspect_ratio}
        request = {"contents": [{"role": "user", "parts": [
            {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(source_bytes).decode("ascii")}},
            {"text": prompt}]}], "generationConfig": generation_config}
        configured_timeout = min(300, max(1, float(model.extra.get("timeout_seconds", 180))))
        operation_budget = min(configured_timeout, remaining_budget_seconds(deadline_epoch))
        connect_timeout = min(10.0, max(0.001, operation_budget / 2.0))
        read_timeout = max(0.001, operation_budget - connect_timeout)
        session = requests.Session()
        session.trust_env = False
        request_started = time.monotonic()
        try:
            # Never automatically retry a paid submission: transport timeout is ambiguous.
            response = session.post(f"{self.OFFICIAL_BASE}/models/{remote_model}:generateContent",
                headers={"x-goog-api-key": provider.api_key, "Content-Type": "application/json"},
                json=request, timeout=(connect_timeout, read_timeout),
                allow_redirects=False, stream=True)
            if response.status_code in (401, 403):
                raise NonRetryableError("PROVIDER_AUTH_FAILED")
            if response.status_code == 429:
                raise NonRetryableError("PROVIDER_RATE_LIMITED")
            if response.status_code != 200:
                raise NonRetryableError("PROVIDER_REJECTED")
            data = bytearray()
            for chunk in response.iter_content(65536):
                remaining_budget_seconds(deadline_epoch)
                if time.monotonic() - request_started > operation_budget:
                    raise NonRetryableError("PROVIDER_TIMEOUT")
                data.extend(chunk)
                if len(data) > self._download_config.max_bytes * 2:
                    raise NonRetryableError("IMAGE_TOO_LARGE")
            body = json.loads(data)
            if body.get("promptFeedback", {}).get("blockReason"):
                raise NonRetryableError("PROVIDER_REJECTED")
            for candidate in body.get("candidates", []):
                if candidate.get("finishReason") in {"SAFETY", "IMAGE_SAFETY", "PROHIBITED_CONTENT"}:
                    raise NonRetryableError("PROVIDER_REJECTED")
                for part in candidate.get("content", {}).get("parts", []):
                    inline = part.get("inlineData") or part.get("inline_data") or {}
                    if inline.get("data") and str(inline.get("mimeType") or inline.get("mime_type", "")).startswith("image/"):
                        raw = base64.b64decode(inline["data"], validate=True)
                        image = normalize_pattern_source(raw, self._download_config)
                        remaining_budget_seconds(deadline_epoch)
                        return ProviderJob(message.taskId, image=image, extra={"usage": body.get("usageMetadata", {})})
            raise NonRetryableError("PROVIDER_EMPTY_RESULT")
        except requests.Timeout as exc:
            raise NonRetryableError("PROVIDER_SUBMIT_UNCERTAIN") from exc
        except (requests.RequestException, ValueError) as exc:
            raise NonRetryableError("PROVIDER_UNAVAILABLE") from exc
        finally:
            session.close()

    def generate(self, message, model, provider):
        # Only the guarded beta profile may pass source bytes to this provider.
        raise NonRetryableError("SOURCE_REQUIRED")

    def estimate_cost(self, model, provider):
        # Conservative request budget, not a bill: official output 0.039 USD/image plus input.
        value = float(model.extra.get("estimated_cost", 0.04))
        if value < 0 or not math.isfinite(value):
            raise NonRetryableError("PROVIDER_UNAVAILABLE")
        return {"amount": value, "currency": "USD",
                "basis": "budget_estimate_1_image_plus_input_not_invoice"}

    def health_check(self, provider):
        result = super().health_check(provider)
        result["eligibilityConfirmed"] = os.environ.get("GEMINI_ELIGIBILITY_CONFIRMED", "false").lower() == "true"
        return result
