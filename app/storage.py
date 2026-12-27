from __future__ import annotations

import logging
import os
import uuid
import re
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta

import boto3
from botocore.config import Config as BotoConfig

from app.config import StorageConfig
from app.errors import NonRetryableError
from app.retry import retry_call

logger = logging.getLogger(__name__)
SHANGHAI_TZ = timezone(timedelta(hours=8))


@dataclass(frozen=True)
class StoredImage:
    url: str
    key: str


class ImageStorage:
    def __init__(self, config: StorageConfig) -> None:
        self._config = config
        self._local_root = Path(os.environ.get("BEAN_REPLAY_OUTPUT_ROOT", "")).resolve() if os.environ.get("BEAN_REPLAY_OUTPUT_ROOT") else None
        if self._local_root:
            self._client = None
            return
        if not config.access_key or not config.secret_key:
            raise NonRetryableError("STORAGE_CREDENTIALS_MISSING")
        credentials = {"aws_access_key_id": config.access_key, "aws_secret_access_key": config.secret_key}
        self._client = boto3.client(
            "s3",
            endpoint_url=config.endpoint or None,
            **credentials,
            region_name=config.region,
            config=BotoConfig(s3={"addressing_style": "path" if config.path_style_access else "virtual"},
                              connect_timeout=5, read_timeout=20, retries={"max_attempts": 0}),
        )

    def upload_png(self, task_id: str, image_bytes: bytes, variant: str | None = None) -> StoredImage:
        key = self._build_object_key(task_id, variant)
        is_beta = variant in {"beta-source", "beta-preview", "beta-pattern-source"}
        if self._local_root:
            if not key.startswith("refined-test/") or not task_id.replace("-", "").replace("_", "").isalnum():
                raise NonRetryableError("invalid refined-test output key")
            target = (self._local_root / key).resolve()
            if not target.is_relative_to(self._local_root):
                raise NonRetryableError("unsafe refined-test output path")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_bytes() != image_bytes:
                raise NonRetryableError("replay output collision")
            if not target.exists():
                target.write_bytes(image_bytes)
            return StoredImage(url=f"replay://{key}", key=key)

        def _upload() -> None:
            self._client.put_object(
                Bucket=self._config.bucket,
                Key=key,
                Body=image_bytes,
                ContentType="image/png",
                ACL="private" if is_beta else "public-read",
                **({"CacheControl": "private, no-store"} if is_beta else {}),
            )

        try:
            retry_call(
                _upload,
                max_attempts=self._config.upload_max_retries,
                interval_seconds=self._config.upload_retry_interval_seconds,
            )
        except Exception as exc:
            raise NonRetryableError("STORAGE_UPLOAD_FAILED") from exc

        if is_beta:
            url = self._client.generate_presigned_url("get_object", Params={"Bucket": self._config.bucket, "Key": key},
                ExpiresIn=min(3600, max(1200, self._config.presign_ttl_seconds)))
        else:
            url = self._build_public_url(key)
        logger.info("上传成功 taskId=%s variant=%s", task_id, variant or "result")
        return StoredImage(url=url, key=key)

    def _build_object_key(self, task_id: str, variant: str | None = None) -> str:
        if self._local_root:
            suffix = f"_{variant}" if variant else ""
            return f"refined-test/{task_id}/{variant or 'result'}.png" if variant else f"refined-test/{task_id}/result.png"
        now = datetime.now(SHANGHAI_TZ)
        prefix = self._config.key_prefix.strip("/")
        if prefix:
            prefix = f"{prefix}/"
        suffix = f"_{variant}" if variant else ""
        if variant in {"beta-source", "beta-preview", "beta-pattern-source"}:
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", task_id):
                raise NonRetryableError("INVALID_STORAGE_TASK_ID")
            beta_prefix = "temp-ai-output" if variant != "beta-source" else "temp-ai-input"
            # The normalized Provider input is a task-owned, replaceable object.
            # Its deterministic key lets Java enqueue deletion before or after a
            # late worker callback; put_object retries remain idempotent.
            if variant == "beta-source":
                return f"{beta_prefix}/{task_id}/provider-source.png"
            if variant == "beta-pattern-source":
                return f"{beta_prefix}/{task_id}/pattern-source.png"
            if variant == "beta-preview":
                return f"{beta_prefix}/{task_id}/preview.png"
            return f"{beta_prefix}/{task_id}/{uuid.uuid4().hex}{suffix}.png"
        return f"{prefix}{now:%Y/%m/%d}/{task_id}{suffix}.png"

    def _build_public_url(self, key: str) -> str:
        base = self._config.public_base_url.rstrip("/")
        if self._config.url_include_bucket:
            return f"{base}/{self._config.bucket}/{key}"
        return f"{base}/{key}"
