from __future__ import annotations

import base64
import binascii
import io
import json
import logging
import math
import re
import time
from typing import Any

import requests
from PIL import Image

from app.config import DownloadConfig, ModelConfig, ProviderConfig
from app.errors import ConfigError, NonRetryableError
from app.models import GenerateMessage
from app.prompt import (
    append_negative_prompt,
    build_final_prompt,
    build_refined_product_source_prompt,
    build_negative_prompt,
    build_seedream_reference_edit_prompt,
    build_seedream_reference_edit_prompt_zh,
    build_seedream_reference_pixel_edit_prompt_zh,
    build_seedream_reference_pixel_edit_prompt_zh_v4,
    build_seedream_small_character_prompt_zh,
    build_seedream_small_character_prompt_zh_v2,
    build_seedream_small_pet_prompt_zh,
)
from app.providers.base import ImageProvider, ProviderCapabilities, ProviderJob
from app.retry import retry_call
from app.seedream_routes import OLD_SEEDREAM_ROUTE, PRO_SEEDREAM_ROUTE, seedream_route, require_window
from app.task_deadline import remaining_budget_seconds

logger = logging.getLogger(__name__)


class SeedreamProvider(ImageProvider):
    """Volcano Ark Seedream image generation provider."""

    CAPABILITIES = ProviderCapabilities(
        image_to_image=True,
        reference_image_generation=True,
        execution_mode="SYNCHRONOUS",
        seed=True,
        reference_strength=True,
        negative_prompt=True,
    )

    DEFAULT_BASE_URL = OLD_SEEDREAM_ROUTE.base_url
    OFFICIAL_BETA_ENDPOINT = OLD_SEEDREAM_ROUTE.endpoint
    TEMP_BETA_PROFILE = OLD_SEEDREAM_ROUTE.pipeline_profile

    def __init__(self, download_config: DownloadConfig) -> None:
        super().__init__(download_config)
        self._session = requests.Session()

    def submit(
        self,
        message: GenerateMessage,
        model: ModelConfig,
        provider: ProviderConfig,
        *,
        source_bytes: bytes | None = None,
        deadline_epoch: float | None = None,
    ) -> ProviderJob:
        """One-shot Ark submission for the temporary beta.

        The legacy ``generate`` path remains available to historical internal
        tooling.  The public beta path is deliberately separate: it accepts only
        the already-normalized in-memory source, pins the official Ark endpoint,
        requests an inline result, and never retries an ambiguous paid submit.
        """
        if (message.pipelineProfile or "").strip().upper() != self.TEMP_BETA_PROFILE:
            raise NonRetryableError("ROUTE_MISMATCH")
        if (provider.base_url or self.DEFAULT_BASE_URL).rstrip("/") != self.DEFAULT_BASE_URL:
            raise NonRetryableError("PROVIDER_REJECTED")
        if not str(provider.api_key or "").strip():
            raise NonRetryableError("PROVIDER_AUTH_FAILED")
        if not source_bytes:
            raise NonRetryableError("SOURCE_REQUIRED")
        if deadline_epoch is None:
            raise NonRetryableError("TASK_DEADLINE_INVALID")
        if any(
            str(value or "").strip()
            for value in (
                message.promptTemplate,
                message.userPrompt,
                message.negativePromptTemplate,
            )
        ):
            raise NonRetryableError("ROUTE_MISMATCH")
        if message.referenceStrength is not None or message.seed is not None:
            raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")
        route = seedream_route(model.key)
        remote_model = str(model.req_key or model.key).strip()
        if (
            model.provider != provider.name
            or remote_model != route.remote_model
        ):
            raise NonRetryableError("ROUTE_MISMATCH")

        from app.beta_images import normalize_image, normalize_pattern_source, validate_image_url
        from app.beta_styles import style_prompt, validate_style_route

        validate_style_route(message, model, provider)

        # The new cartoon route sends normalized bytes directly. The worker has
        # already fetched its owned source; no second provider-readable upload
        # is needed. Historical no-style requests retain the URL contract.
        normalized_source = normalize_image(bytes(source_bytes), self._download_config)
        if len(normalized_source) > self._download_config.max_bytes:
            raise NonRetryableError("IMAGE_TOO_LARGE")
        if message.imageUrl:
            validate_image_url(message.imageUrl, self._download_config.allowed_source_hosts)
        if message.styleKey == "cartoon":
            with Image.open(io.BytesIO(normalized_source)) as source_image:
                ratio = source_image.width / source_image.height
                if not 1 / route.max_aspect_ratio <= ratio <= route.max_aspect_ratio:
                    raise NonRetryableError("IMAGE_INVALID")
            # Official Ark image parameter accepts data:image/png;base64,... .
            source_input = "data:image/png;base64," + base64.b64encode(normalized_source).decode("ascii")
        else:
            if not message.imageUrl:
                raise NonRetryableError("SOURCE_REQUIRED")
            source_input = message.imageUrl
        size = str(model.extra.get("size", route.default_size)).strip().upper()
        if size not in route.allowed_sizes:
            raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")
        explicit = route is PRO_SEEDREAM_ROUTE or message.patternSizingMode in {
            "AUTO_DETAIL_V1", "AUTO_CRAFT_V2", "AUTO_CONTINUOUS_V3",
        }
        if explicit:
            # Preserve the normalized source ratio within the contract's pixel tier.
            with Image.open(io.BytesIO(normalized_source)) as source_image:
                ratio = source_image.width / source_image.height
            if not 1 / route.max_aspect_ratio <= ratio <= route.max_aspect_ratio:
                raise NonRetryableError("IMAGE_INVALID")
            width = round(math.sqrt(route.target_axis * route.target_axis * ratio))
            height = round(math.sqrt(route.target_axis * route.target_axis / ratio))
            # Rounding near the supported endpoints must not exceed 16:1.
            width, height = (min(width, route.max_aspect_ratio * height),
                             min(height, route.max_aspect_ratio * width))
            if not route.min_pixels <= width * height <= route.max_pixels:
                raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")
            size = f"{width}x{height}"

        # Temporary Beta forwards only the fixed server-owned mode prompt.
        prompt = style_prompt(message)
        payload: dict[str, Any] = {
            "model": remote_model,
            "prompt": prompt,
            "image": source_input,
            "size": size,
            "response_format": route.response_format,
            "watermark": bool(model.extra.get("watermark", False)),
            "sequential_image_generation": route.sequential_image_generation,
            "stream": route.stream,
        }
        configured_timeout = min(
            300.0,
            max(1.0, float(model.extra.get("timeout_seconds", 180))),
        )
        operation_budget = min(
            configured_timeout,
            remaining_budget_seconds(deadline_epoch),
        )
        connect_timeout = min(10.0, max(0.001, operation_budget / 2.0))
        read_timeout = max(0.001, operation_budget - connect_timeout)
        response_limit = max(1024, self._download_config.max_bytes * 2)
        request_started = time.monotonic()
        session = requests.Session()
        session.trust_env = False
        response = None
        try:
            require_window(route, model.extra)
            response = session.post(
                self.OFFICIAL_BETA_ENDPOINT,
                headers={
                    "Authorization": f"Bearer {provider.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=(connect_timeout, read_timeout),
                allow_redirects=False,
                stream=True,
            )
            if response.status_code in {401, 403}:
                raise NonRetryableError("PROVIDER_AUTH_FAILED")
            if response.status_code == 429:
                raise NonRetryableError("PROVIDER_RATE_LIMITED")
            if response.status_code in {202, 408, 504} or 500 <= response.status_code <= 599:
                # Ark or an intermediate gateway may fail after accepting the request.
                raise NonRetryableError("PROVIDER_SUBMIT_UNCERTAIN")
            if response.status_code != 200:
                raise NonRetryableError("PROVIDER_REJECTED")

            raw_response = bytearray()
            for chunk in response.iter_content(65536):
                remaining_budget_seconds(deadline_epoch)
                if time.monotonic() - request_started > operation_budget:
                    raise NonRetryableError("PROVIDER_TIMEOUT")
                if chunk:
                    raw_response.extend(chunk)
                if len(raw_response) > response_limit:
                    raise NonRetryableError("IMAGE_TOO_LARGE")
            body = json.loads(bytes(raw_response).decode("utf-8"))
            if route is PRO_SEEDREAM_ROUTE and (
                not isinstance(body, dict) or body.get("model", remote_model) != remote_model
                or not isinstance(body.get("data"), list) or len(body["data"]) != 1
            ):
                raise NonRetryableError("PROVIDER_SUBMIT_UNCERTAIN")
            encoded = self._extract_beta_b64(body)
            if len(encoded) > response_limit:
                raise NonRetryableError("IMAGE_TOO_LARGE")
            result = base64.b64decode(encoded, validate=True)
            if not result:
                raise NonRetryableError("PROVIDER_EMPTY_RESULT")
            if len(result) > self._download_config.max_bytes:
                raise NonRetryableError("IMAGE_TOO_LARGE")
            if explicit:
                try:
                    with Image.open(io.BytesIO(result)) as actual:
                        if actual.size != (width, height):
                            raise NonRetryableError("IMAGE_INVALID")
                except (OSError, ValueError, Image.DecompressionBombError):
                    raise NonRetryableError("IMAGE_INVALID") from None
            normalized = normalize_pattern_source(result, self._download_config)
            remaining_budget_seconds(deadline_epoch)
            return ProviderJob(message.taskId, status="SUCCEEDED", image=normalized)
        except NonRetryableError as exc:
            # HTTP 200 + undecodable, wrong model, wrong count or wrong dimensions
            # cannot prove non-billing. Keep the original hold for reconciliation.
            if (route is PRO_SEEDREAM_ROUTE and response is not None
                    and response.status_code == 200):
                raise NonRetryableError("PROVIDER_SUBMIT_UNCERTAIN") from exc
            raise
        except requests.RequestException as exc:
            # A transport failure cannot prove that Ark did not accept/bill the
            # request.  The ledger terminalizes this task; no automatic resubmit.
            raise NonRetryableError("PROVIDER_SUBMIT_UNCERTAIN") from exc
        except (ValueError, TypeError, UnicodeError, binascii.Error) as exc:
            code = "PROVIDER_SUBMIT_UNCERTAIN" if route is PRO_SEEDREAM_ROUTE else "PROVIDER_FAILED"
            raise NonRetryableError(code) from exc
        finally:
            if response is not None:
                response.close()
            session.close()

    def fetch_result(
        self,
        job: ProviderJob,
        model: ModelConfig,
        provider: ProviderConfig,
        *,
        deadline_epoch: float | None = None,
    ) -> bytes:
        del model
        if (provider.base_url or self.DEFAULT_BASE_URL).rstrip("/") != self.DEFAULT_BASE_URL:
            raise NonRetryableError("PROVIDER_REJECTED")
        remaining_budget_seconds(deadline_epoch)
        if job.status != "SUCCEEDED" or not job.image:
            raise NonRetryableError("PROVIDER_EMPTY_RESULT")
        if len(job.image) > self._download_config.max_bytes:
            raise NonRetryableError("IMAGE_TOO_LARGE")
        return bytes(job.image)

    @staticmethod
    def _extract_beta_b64(payload: Any) -> str:
        if not isinstance(payload, dict) or payload.get("error"):
            raise NonRetryableError("PROVIDER_REJECTED")
        data = payload.get("data")
        if not isinstance(data, list):
            raise NonRetryableError("PROVIDER_EMPTY_RESULT")
        for item in data:
            if not isinstance(item, dict):
                continue
            encoded = item.get("b64_json")
            if isinstance(encoded, str) and encoded:
                return encoded
        # URL output is intentionally not accepted by the beta route.
        raise NonRetryableError("PROVIDER_EMPTY_RESULT")

    def generate(
        self,
        message: GenerateMessage,
        model: ModelConfig,
        provider: ProviderConfig,
    ) -> bytes:
        if not provider.api_key.strip():
            raise ConfigError(f"provider {provider.name}: missing api_key")

        extra = model.extra
        small_mode = (message.sizeMode or "").strip().lower() == "small"
        small_prompt_guidance = str(
            extra.get("small_prompt_guidance", True)
        ).strip().lower() not in {"false", "0", "no", "off"}
        prompt_size_mode = (
            message.sizeMode if not small_mode or small_prompt_guidance else None
        )
        prompt_mode = str(extra.get("prompt_mode", "legacy")).strip().lower()
        refined_beta = (message.pipelineProfile or "").strip().upper() == "REFINED_BETA_V1"
        if refined_beta:
            prompt = build_refined_product_source_prompt(
                message.promptTemplate,
                message.userPrompt,
            )
        elif prompt_mode == "concise_small_character_zh_v2":
            prompt = build_seedream_small_character_prompt_zh_v2(
                message.promptTemplate,
                message.userPrompt,
                prompt_size_mode,
            )
        elif prompt_mode == "concise_small_character_zh_v1":
            prompt = build_seedream_small_character_prompt_zh(
                message.promptTemplate,
                message.userPrompt,
                prompt_size_mode,
            )
        elif prompt_mode == "concise_small_pet_zh_v1":
            prompt = build_seedream_small_pet_prompt_zh(
                message.promptTemplate,
                message.userPrompt,
                prompt_size_mode,
            )
        elif prompt_mode == "concise_reference_pixel_edit_zh_v4":
            prompt = build_seedream_reference_pixel_edit_prompt_zh_v4(
                message.promptTemplate,
                message.userPrompt,
                prompt_size_mode,
            )
        elif prompt_mode == "concise_reference_pixel_edit_zh_v3":
            prompt = build_seedream_reference_pixel_edit_prompt_zh(
                message.promptTemplate,
                message.userPrompt,
                prompt_size_mode,
            )
        elif prompt_mode == "concise_reference_edit_zh_v2":
            prompt = build_seedream_reference_edit_prompt_zh(
                message.promptTemplate,
                message.userPrompt,
                prompt_size_mode,
            )
        elif prompt_mode == "concise_reference_edit_v1":
            prompt = build_seedream_reference_edit_prompt(
                message.promptTemplate,
                message.userPrompt,
                prompt_size_mode,
            )
        else:
            prompt = append_negative_prompt(
                build_final_prompt(
                    message.promptTemplate,
                    message.userPrompt,
                    prompt_size_mode,
                ),
                build_negative_prompt(message.negativePromptTemplate),
            )

        reference_content_ratio = (
            message.referenceStrength
            if message.referenceStrength is not None
            else extra.get("reference_content_ratio", 1.0)
        )
        reference_detail_scale = extra.get("reference_detail_scale", 0.70)
        if small_mode and message.referenceStrength is None:
            reference_content_ratio = extra.get("small_reference_content_ratio", 0.60)
        if small_mode:
            reference_detail_scale = extra.get("small_reference_detail_scale", 0.50)

        reference_detail_mode = str(extra.get("reference_detail_mode", "")).strip().lower()
        if reference_detail_mode:
            reference_image = self._prepare_reference_images(
                message.imageUrl.strip(),
                reference_content_ratio,
                reference_detail_mode,
                extra.get("reference_detail_box"),
                reference_detail_scale,
            )
            prompt = self._prepend_reference_detail_instruction(prompt)
        else:
            reference_image = self._prepare_reference_image(
                message.imageUrl.strip(),
                reference_content_ratio,
            )
        style_reference_url = str(extra.get("style_reference_url", "")).strip()
        if style_reference_url:
            reference_image, style_index = self._append_style_reference(
                reference_image,
                style_reference_url,
            )
            prompt = self._prepend_style_reference_instruction(prompt, style_index)
        output_format = extra.get("output_format", "png")
        output_url = self._generate_image_url(
            provider=provider,
            model=model,
            prompt=prompt,
            image_url=reference_image,
            size=str(extra.get("size", "2K")),
            output_format=None if output_format is None else str(output_format),
            response_format=str(extra.get("response_format", "url")),
            watermark=bool(extra.get("watermark", False)),
            sequential_image_generation=str(
                extra.get("sequential_image_generation", "disabled")
            ),
            optimize_prompt_options=extra.get("optimize_prompt_options"),
            seed=message.seed if message.seed is not None else extra.get("seed"),
            guidance_scale=extra.get("guidance_scale"),
        )
        image_bytes = self._download_image(output_url)
        return self._to_png_bytes(image_bytes)

    def _prepare_reference_images(
        self,
        image_url: str,
        content_ratio: Any,
        detail_mode: str,
        detail_box: Any = None,
        detail_scale: Any = 0.70,
    ) -> list[str]:
        if detail_mode != "upper_face_band":
            raise ConfigError(f"unsupported Seedream reference_detail_mode: {detail_mode}")
        if not image_url:
            return []

        source = self._download_reference_source(image_url)
        full_reference = self._prepare_reference_image_from_source(
            source,
            image_url,
            content_ratio,
        )
        detail_reference = self._prepare_upper_face_reference(
            source,
            detail_box,
            detail_scale,
        )
        logger.info(
            "prepared Seedream multi-reference detailMode=%s sourcePresent=%s",
            detail_mode,
            bool(image_url),
        )
        return [full_reference, detail_reference]

    def _prepare_reference_image(self, image_url: str, content_ratio: Any) -> str:
        if not image_url:
            return image_url
        ratio = self._content_ratio(content_ratio)
        if ratio >= 0.999:
            return image_url

        source = self._download_reference_source(image_url)
        return self._prepare_reference_image_from_source(
            source,
            image_url,
            ratio,
        )

    @staticmethod
    def _append_style_reference(
        reference_image: str | list[str],
        style_reference_url: str,
    ) -> tuple[list[str], int]:
        if not style_reference_url.startswith(("https://", "http://", "data:image/")):
            raise ConfigError("Seedream style_reference_url must be an image URL or data URL")
        references = list(reference_image) if isinstance(reference_image, list) else []
        if isinstance(reference_image, str) and reference_image:
            references.append(reference_image)
        references.append(style_reference_url)
        return references, len(references)

    def _prepare_reference_image_from_source(
        self,
        source: Image.Image,
        image_url: str,
        content_ratio: Any,
    ) -> str:
        ratio = self._content_ratio(content_ratio)
        if ratio >= 0.999:
            return image_url

        image = source.copy()
        canvas_size = max(image.width, image.height)
        target_size = max(256, round(canvas_size * ratio))
        image.thumbnail((target_size, target_size), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (canvas_size, canvas_size), (250, 248, 244))
        canvas.paste(
            image,
            ((canvas_size - image.width) // 2, (canvas_size - image.height) // 2),
        )
        encoded = self._encode_jpeg_data_url(canvas)
        logger.info(
            "prepared Seedream reference image contentRatio=%.3f sourcePresent=%s",
            ratio,
            bool(image_url),
        )
        return encoded

    def _download_reference_source(self, image_url: str) -> Image.Image:
        try:
            response = self._session.get(
                image_url,
                timeout=self._download_config.timeout_seconds,
            )
            response.raise_for_status()
            with Image.open(io.BytesIO(response.content)) as source:
                return source.convert("RGB")
        except (requests.RequestException, OSError) as exc:
            raise NonRetryableError(
                f"failed to prepare Seedream reference image: {exc}"
            ) from exc

    def _prepare_upper_face_reference(
        self,
        source: Image.Image,
        detail_box: Any,
        detail_scale: Any = 0.70,
    ) -> str:
        x0, y0, x1, y1 = self._normalized_detail_box(detail_box)
        crop = source.crop(
            (
                round(source.width * x0),
                round(source.height * y0),
                round(source.width * x1),
                round(source.height * y1),
            )
        )
        canvas = Image.new("RGB", (1024, 1024), (250, 248, 244))
        scale = self._reference_detail_scale(detail_scale)
        max_width = round(canvas.width * scale)
        crop.thumbnail((max_width, round(max_width * 2 / 3)), Image.Resampling.LANCZOS)
        canvas.paste(
            crop,
            ((canvas.width - crop.width) // 2, (canvas.height - crop.height) // 2),
        )
        return self._encode_jpeg_data_url(canvas)

    @staticmethod
    def _content_ratio(content_ratio: Any) -> float:
        try:
            ratio = float(content_ratio)
        except (TypeError, ValueError):
            ratio = 1.0
        return min(1.0, max(0.4, ratio))

    @staticmethod
    def _normalized_detail_box(detail_box: Any) -> tuple[float, float, float, float]:
        default = (0.14, 0.20, 0.86, 0.62)
        if detail_box is None:
            return default
        if not isinstance(detail_box, (list, tuple)) or len(detail_box) != 4:
            raise ConfigError("Seedream reference_detail_box must contain four normalized numbers")
        try:
            values = tuple(float(value) for value in detail_box)
        except (TypeError, ValueError) as exc:
            raise ConfigError("Seedream reference_detail_box contains a non-number") from exc
        x0, y0, x1, y1 = values
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ConfigError("Seedream reference_detail_box must be within [0, 1]")
        if x1 - x0 < 0.20 or y1 - y0 < 0.12:
            raise ConfigError("Seedream reference_detail_box is too small")
        return x0, y0, x1, y1

    @staticmethod
    def _reference_detail_scale(detail_scale: Any) -> float:
        try:
            value = float(detail_scale)
        except (TypeError, ValueError) as exc:
            raise ConfigError("Seedream reference_detail_scale must be a number") from exc
        if not 0.35 <= value <= 0.80:
            raise ConfigError("Seedream reference_detail_scale must be within [0.35, 0.80]")
        return value

    @staticmethod
    def _encode_jpeg_data_url(image: Image.Image) -> str:
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=94, optimize=True)
        encoded = base64.b64encode(output.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    @staticmethod
    def _prepend_reference_detail_instruction(prompt: str) -> str:
        instruction = (
            "图1是唯一的主体与整体构图参考。图2只是从图1裁出的同一主体眼部细节，"
            "不是第二个主体，也不代表输出构图。仅用图2核对原有眼型、内外眼角、"
            "睁开程度、虹膜颜色、瞳孔大小和视线；保持这些比例，禁止放大眼睛或改成通用卡通大眼。"
            "最终主体大小、头身比例和四周留白只按图1，禁止采用图2的局部近景尺度。"
        )
        return f"{instruction}\n{prompt}"

    @staticmethod
    def _prepend_style_reference_instruction(prompt: str, style_index: int) -> str:
        instruction = (
            f"图{style_index}只作为视觉风格参考，不是第二个主体。只参考它的角色简化程度、"
            "主体与留白比例、连续大色块、轮廓粗细和颜色层次数量；禁止复制该图的人物身份、"
            "性别、发型、发色、服装、配饰、姿势、背景内容或文字。最终主体身份、眼型、视线、"
            "发型和服装主色只来自图1；图2若存在，仍只用于核对图1的眼部细节。"
        )
        return f"{instruction}\n{prompt}"

    def _generate_image_url(
        self,
        *,
        provider: ProviderConfig,
        model: ModelConfig,
        prompt: str,
        image_url: str | list[str],
        size: str,
        output_format: str | None,
        response_format: str,
        watermark: bool,
        sequential_image_generation: str,
        optimize_prompt_options: Any,
        seed: Any,
        guidance_scale: Any = None,
    ) -> str:
        endpoint = self._endpoint(provider)
        payload: dict[str, Any] = {
            "model": model.req_key or model.key,
            "prompt": prompt,
            "size": size,
            "response_format": response_format,
            "watermark": watermark,
            "sequential_image_generation": sequential_image_generation,
            "stream": False,
        }
        if output_format:
            payload["output_format"] = output_format
        if image_url:
            payload["image"] = image_url
        if optimize_prompt_options is not None:
            payload["optimize_prompt_options"] = optimize_prompt_options
        if seed is not None and str(seed).strip().lower() not in {"", "random"}:
            payload["seed"] = int(seed)
        if guidance_scale is not None:
            try:
                guidance = float(guidance_scale)
            except (TypeError, ValueError) as exc:
                raise ConfigError("Seedream guidance_scale must be a number") from exc
            if not 1.0 <= guidance <= 10.0:
                raise ConfigError("Seedream guidance_scale must be within [1, 10]")
            payload["guidance_scale"] = guidance

        headers = {
            "Authorization": f"Bearer {provider.api_key}",
            "Content-Type": "application/json",
        }

        logger.info(
            "calling Seedream modelKey=%s reqKey=%s prompt_len=%d referenceMode=%s",
            model.key,
            model.req_key,
            len(prompt),
            "multiple" if isinstance(image_url, list) else bool(image_url),
        )

        try:
            resp = self._session.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=float(
                    model.extra.get(
                        "timeout_seconds",
                        self._download_config.timeout_seconds,
                    )
                ),
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.HTTPError as exc:
            response = exc.response
            body = ""
            if response is not None:
                body = response.text[:1000]
            if SeedreamProvider._is_account_overdue(body):
                raise NonRetryableError("SEEDREAM_ACCOUNT_OVERDUE") from exc
            raise NonRetryableError("SEEDREAM_REQUEST_FAILED") from exc
        except requests.RequestException as exc:
            raise NonRetryableError("SEEDREAM_REQUEST_FAILED") from exc
        except ValueError as exc:
            raise NonRetryableError("SEEDREAM_INVALID_RESPONSE") from exc

        return self._extract_image_url(data)

    @classmethod
    def _endpoint(cls, provider: ProviderConfig) -> str:
        base_url = (provider.base_url or cls.DEFAULT_BASE_URL).rstrip("/")
        return f"{base_url}/images/generations"

    @staticmethod
    def _extract_image_url(payload: dict[str, Any]) -> str:
        error = payload.get("error")
        if error:
            if SeedreamProvider._is_account_overdue(error):
                raise NonRetryableError("SEEDREAM_ACCOUNT_OVERDUE")
            raise NonRetryableError("SEEDREAM_GENERATION_FAILED")

        data = payload.get("data")
        if not isinstance(data, list) or not data:
            raise NonRetryableError("SEEDREAM_INVALID_RESPONSE")

        for item in data:
            if not isinstance(item, dict):
                continue
            item_error = item.get("error")
            if item_error:
                if SeedreamProvider._is_account_overdue(item_error):
                    raise NonRetryableError("SEEDREAM_ACCOUNT_OVERDUE")
                raise NonRetryableError("SEEDREAM_GENERATION_FAILED")
            url = str(item.get("url") or "").strip()
            if url:
                return url

        raise NonRetryableError("SEEDREAM_INVALID_RESPONSE")

    @staticmethod
    def _is_account_overdue(value: Any) -> bool:
        lowered = str(value).lower()
        return "accountoverdueerror" in lowered or "overdue balance" in lowered

    def _download_image(self, url: str) -> bytes:
        def _do_download() -> bytes:
            resp = self._session.get(url, timeout=self._download_config.timeout_seconds)
            resp.raise_for_status()
            if not resp.content:
                raise NonRetryableError("downloaded Seedream image is empty")
            return resp.content

        try:
            return retry_call(
                _do_download,
                max_attempts=self._download_config.max_retries,
                interval_seconds=self._download_config.retry_interval_seconds,
                retryable_exceptions=(requests.RequestException, NonRetryableError),
            )
        except Exception as exc:
            raise NonRetryableError("SEEDREAM_RESULT_DOWNLOAD_FAILED") from exc

    @staticmethod
    def _to_png_bytes(raw_bytes: bytes) -> bytes:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                converted = (
                    img.convert("RGBA")
                    if img.mode in ("RGBA", "LA")
                    else img.convert("RGB")
                )
                buf = io.BytesIO()
                converted.save(buf, format="PNG")
                return buf.getvalue()
        except Exception as exc:
            raise NonRetryableError(
                f"failed to convert Seedream image to PNG: {exc}"
            ) from exc
