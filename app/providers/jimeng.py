from __future__ import annotations

import io
import json
import logging
import time
from typing import Any

import requests
from PIL import Image
from volcengine.visual.VisualService import VisualService

from app.config import DownloadConfig, ModelConfig, ProviderConfig
from app.errors import ConfigError, NonRetryableError
from app.models import GenerateMessage
from app.prompt import append_negative_prompt, build_final_prompt, build_negative_prompt
from app.providers.base import ImageProvider, ProviderCapabilities, ProviderJob
from app.retry import retry_call
from app.task_deadline import remaining_budget_seconds

logger = logging.getLogger(__name__)


class _OfficialVisualSession(requests.Session):
    """The upstream SDK defaults to HTTP; the beta always pins official HTTPS."""
    def __init__(self):
        super().__init__()
        self.trust_env = False
        self.operation_timeout_seconds: float | None = None

    def request(self, method, url, **kwargs):
        from urllib.parse import urlsplit
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.hostname != "visual.volcengineapi.com" or parsed.port not in (None, 443):
            raise NonRetryableError("PROVIDER_REJECTED")
        kwargs["allow_redirects"] = False
        budget = self.operation_timeout_seconds
        if budget is None:
            kwargs["timeout"] = (10, 20)
        else:
            budget = max(0.002, min(30.0, float(budget)))
            connect = min(10.0, max(0.001, budget / 2.0))
            kwargs["timeout"] = (connect, max(0.001, budget - connect))
        return super().request(method, url, **kwargs)


class JimengProvider(ImageProvider):
    """即梦图片生成 4.0（official req_key=t2i_v40_jimeng）。"""

    CAPABILITIES = ProviderCapabilities(
        image_to_image=True,
        reference_image_generation=True,
        execution_mode="ASYNCHRONOUS",
        reference_strength=True,
        negative_prompt=True,
    )

    def __init__(self, download_config: DownloadConfig) -> None:
        super().__init__(download_config)
        self._visual_cache: dict[str, VisualService] = {}

    def _get_client(self, provider: ProviderConfig) -> VisualService:
        if provider.name not in self._visual_cache:
            self._visual_cache[provider.name] = self._build_client(provider)
        return self._visual_cache[provider.name]

    def submit(self, message, model, provider, *, source_bytes=None, deadline_epoch=None):
        # Retain the deployed official adapter and its documented URL input.
        # The beta handler uploads the normalized, EXIF-free source first.
        if (provider.base_url or "visual.volcengineapi.com") != "visual.volcengineapi.com":
            raise NonRetryableError("PROVIDER_REJECTED")
        if not message.imageUrl:
            raise NonRetryableError("SOURCE_REQUIRED")
        remaining = remaining_budget_seconds(deadline_epoch)
        client = self._get_client(provider)
        client.set_scheme("https")
        client.session = _OfficialVisualSession()
        client.session.operation_timeout_seconds = remaining
        client.set_connection_timeout(10)
        client.set_socket_timeout(20)
        from app.beta_prompts import mode_prompt
        prompt = append_negative_prompt(
            mode_prompt(message.mode),
            build_negative_prompt(message.negativePromptTemplate),
        )
        scale = (
            float(message.referenceStrength)
            if message.referenceStrength is not None
            else float(model.extra.get("scale", 0.5))
        )
        try:
            task = self._submit_task(client=client, model=model, prompt=prompt, image_url=message.imageUrl,
                scale=scale, force_single=True)
            return ProviderJob(task, status="PENDING")
        except Exception as exc:
            raise NonRetryableError("PROVIDER_SUBMIT_UNCERTAIN") from exc

    def query(self, job, model, provider, *, timeout_seconds=None):
        try:
            client = self._get_client(provider)
            if isinstance(client.session, _OfficialVisualSession):
                client.session.operation_timeout_seconds = timeout_seconds
            result = client.cv_sync2async_get_result({"req_key": model.req_key,
                "task_id": job.id, "req_json": self._req_json(True)})
            if result.get("code") != 10000:
                raise NonRetryableError("PROVIDER_FAILED")
            status = (result.get("data") or {}).get("status")
            if status == "done":
                return ProviderJob(job.id, extra={"url": self._extract_image_url(result)})
            if status in {"not_found", "expired", "failed", "error"}:
                raise NonRetryableError("PROVIDER_FAILED")
            return ProviderJob(job.id, status="RUNNING")
        except NonRetryableError:
            raise
        except Exception as exc:
            raise NonRetryableError("PROVIDER_UNAVAILABLE") from exc

    def fetch_result(self, job, model, provider, *, deadline_epoch=None):
        from app.beta_images import fetch_image, normalize_pattern_source
        remaining_budget_seconds(deadline_epoch)
        return normalize_pattern_source(
            fetch_image(
                job.extra["url"],
                self._download_config,
                source=False,
                deadline_epoch=deadline_epoch,
            ),
            self._download_config,
        )

    @staticmethod
    def _build_client(provider: ProviderConfig) -> VisualService:
        ak = provider.api_key
        sk = provider.api_secret
        if not ak or not sk:
            raise ConfigError(
                f"provider {provider.name}: 缺少 api_key（AK）或 api_secret（SK）"
            )

        svc = VisualService()
        svc.set_scheme("https")
        svc.set_ak(ak)
        svc.set_sk(sk)
        if provider.base_url:
            svc.set_host(provider.base_url)
        return svc

    def generate(
        self,
        message: GenerateMessage,
        model: ModelConfig,
        provider: ProviderConfig,
    ) -> bytes:

        prompt = append_negative_prompt(
            build_final_prompt(
                message.promptTemplate,
                message.userPrompt,
                message.sizeMode,
            ),
            build_negative_prompt(message.negativePromptTemplate),
        )
        extra = model.extra
        scale = float(extra.get("scale", 0.5))
        force_single = bool(extra.get("force_single", True))
        poll_interval = float(extra.get("poll_interval_seconds", 2))
        timeout_seconds = float(extra.get("timeout_seconds", 300))
        return_url = bool(extra.get("return_url", True))

        logger.info(
            "调用即梦 taskId=%s modelKey=%s provider=%s prompt_len=%d hasImage=%s",
            message.taskId,
            model.key,
            provider.name,
            len(prompt),
            bool(message.imageUrl),
        )

        client = self._get_client(provider)
        jimeng_task_id = self._submit_task(
            client=client,
            model=model,
            prompt=prompt,
            image_url=message.imageUrl.strip(),
            scale=scale,
            force_single=force_single,
        )
        logger.info("即梦任务已提交 taskId=%s jimeng_task_id=%s", message.taskId, jimeng_task_id)

        result = self._wait_task(
            client=client,
            model=model,
            jimeng_task_id=jimeng_task_id,
            poll_interval_sec=poll_interval,
            timeout_sec=timeout_seconds,
            return_url=return_url,
        )
        image_url = self._extract_image_url(result)
        raw_bytes = self._download_image(image_url)
        return self._to_png_bytes(raw_bytes)

    @staticmethod
    def _req_json(return_url: bool) -> str:
        return json.dumps({"return_url": return_url}, separators=(",", ":"))

    @staticmethod
    def _submit_task(
        *,
        client: VisualService,
        model: ModelConfig,
        prompt: str,
        image_url: str,
        scale: float,
        force_single: bool,
    ) -> str:
        form: dict[str, Any] = {
            "req_key": model.req_key,
            "prompt": prompt,
            "scale": scale,
            "force_single": force_single,
        }
        if image_url:
            form["image_urls"] = [image_url]
        resp = client.cv_sync2async_submit_task(form)
        if resp.get("code") != 10000:
            raise NonRetryableError(f"即梦提交失败: {json.dumps(resp, ensure_ascii=False)}")
        task_id = (resp.get("data") or {}).get("task_id")
        if not task_id:
            raise NonRetryableError(f"即梦提交响应缺少 task_id: {json.dumps(resp, ensure_ascii=False)}")
        return str(task_id)

    @staticmethod
    def _wait_task(
        *,
        client: VisualService,
        model: ModelConfig,
        jimeng_task_id: str,
        poll_interval_sec: float,
        timeout_sec: float,
        return_url: bool,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_sec
        last: dict[str, Any] = {}

        while time.monotonic() < deadline:
            last = client.cv_sync2async_get_result(
                {
                    "req_key": model.req_key,
                    "task_id": jimeng_task_id,
                    "req_json": JimengProvider._req_json(return_url),
                }
            )
            if last.get("code") != 10000:
                raise NonRetryableError(f"即梦查询失败: {json.dumps(last, ensure_ascii=False)}")

            status = (last.get("data") or {}).get("status")
            if status == "done":
                return last
            if status in ("not_found", "expired"):
                raise NonRetryableError(f"即梦任务异常结束: {json.dumps(last, ensure_ascii=False)}")
            time.sleep(poll_interval_sec)

        raise NonRetryableError(f"即梦任务超时: {json.dumps(last, ensure_ascii=False)}")

    @staticmethod
    def _extract_image_url(result: dict[str, Any]) -> str:
        data = result.get("data") or {}
        urls = data.get("image_urls") or []
        for item in urls:
            if isinstance(item, str) and item.strip() and not item.startswith("data:image/"):
                return item.strip()

        for item in data.get("binary_data_base64") or []:
            if isinstance(item, str) and item.startswith("http"):
                return item.strip()

        raise NonRetryableError("即梦结果中未找到可下载的图片 URL")

    def _download_image(self, url: str) -> bytes:
        download_cfg = self._download_config

        def _do_download() -> bytes:
            resp = requests.get(url, timeout=download_cfg.timeout_seconds)
            resp.raise_for_status()
            if not resp.content:
                raise NonRetryableError("下载即梦结果图为空")
            return resp.content

        try:
            return retry_call(
                _do_download,
                max_attempts=download_cfg.max_retries,
                interval_seconds=download_cfg.retry_interval_seconds,
                retryable_exceptions=(requests.RequestException, NonRetryableError),
            )
        except Exception as exc:
            raise NonRetryableError("JIMENG_RESULT_DOWNLOAD_FAILED") from exc

    @staticmethod
    def _to_png_bytes(raw_bytes: bytes) -> bytes:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                    converted = img.convert("RGBA")
                else:
                    converted = img.convert("RGB")
                buf = io.BytesIO()
                converted.save(buf, format="PNG")
                return buf.getvalue()
        except Exception as exc:
            raise NonRetryableError(f"转换 PNG 失败: {exc}") from exc
