from __future__ import annotations

import logging
from typing import Any

import requests

from app.config import ServiceConfig
from app.models import CallbackPayload
from app.retry import retry_call

logger = logging.getLogger(__name__)


class BackendCallbackClient:
    def __init__(self, config: ServiceConfig) -> None:
        self._config = config
        self._session = requests.Session()
        # The callback carries a service credential; never inherit ambient
        # HTTP(S)_PROXY settings that could receive that header.
        self._session.trust_env = False
        self._session.headers.update(
            {
                "Content-Type": "application/json",
                "X-AI-Service-Token": config.callback_token,
            }
        )

    def processing(self, task_id: str, trace_id: str | None = None) -> None:
        self._send(
            CallbackPayload(
                taskId=task_id,
                traceId=trace_id,
                status="PROCESSING",
                aiImageUrl=None,
                errorMessage=None,
            )
        )

    def success(
        self,
        task_id: str,
        image_url: str,
        *,
        image_key: str | None = None,
        raw_image_url: str | None = None,
        raw_image_key: str | None = None,
        size_mode: str | None = None,
        grid_min: int | None = None,
        grid_max: int | None = None,
        detected_grid_width: int | None = None,
        detected_grid_height: int | None = None,
        final_grid_width: int | None = None,
        final_grid_height: int | None = None,
        perfect_pixel_status: str | None = None,
        perfect_pixel_error: str | None = None,
        pattern_result: dict[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> None:
        self._send(
            CallbackPayload(
                taskId=task_id,
                traceId=trace_id,
                status="SUCCESS",
                aiImageUrl=image_url,
                aiImageKey=image_key,
                rawAiImageUrl=raw_image_url,
                rawAiImageKey=raw_image_key,
                sizeMode=size_mode,
                gridMin=grid_min,
                gridMax=grid_max,
                detectedGridWidth=detected_grid_width,
                detectedGridHeight=detected_grid_height,
                finalGridWidth=final_grid_width,
                finalGridHeight=final_grid_height,
                perfectPixelStatus=perfect_pixel_status,
                perfectPixelError=perfect_pixel_error,
                patternResult=pattern_result,
                errorMessage=None,
            )
        )

    def failed(self, task_id: str, error_message: str, *, trace_id: str | None = None) -> None:
        self._send(
            CallbackPayload(
                taskId=task_id,
                traceId=trace_id,
                status="FAILED",
                aiImageUrl=None,
                errorMessage=error_message[:2000],
            )
        )

    def _send(self, payload: CallbackPayload) -> None:
        body = payload.model_dump(mode="json")

        def _post() -> None:
            resp = self._session.post(
                self._config.callback_url,
                json=body,
                timeout=self._config.callback_timeout_seconds,
                allow_redirects=False,
            )
            if not (200 <= resp.status_code < 300):
                raise RuntimeError(f"CALLBACK_HTTP_{resp.status_code}")

            try:
                data = resp.json()
            except ValueError as exc:
                raise RuntimeError("CALLBACK_INVALID_JSON") from exc

            code = data.get("code")
            if code != 0:
                raise RuntimeError("CALLBACK_BUSINESS_REJECTED")

        try:
            retry_call(
                _post,
                max_attempts=self._config.callback_max_retries,
                interval_seconds=self._config.callback_retry_interval_seconds,
            )
            logger.info("回调成功 taskId=%s status=%s", payload.taskId, payload.status)
        except Exception as exc:
            logger.error(
                "回调最终失败 taskId=%s status=%s error=%s",
                payload.taskId,
                payload.status,
                type(exc).__name__,
            )
            raise

    def send_payload(self, payload: CallbackPayload) -> None:
        self._send(payload)
