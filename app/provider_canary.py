"""One-shot Jimeng result-host discovery using a fixed non-user fixture.

The probe intentionally stops after submit/poll and URL hostname parsing. It
does not download the result, upload output, send callbacks, or expose remote
identifiers. Its receipt is claimed with O_EXCL before the paid submission and
is never removed, so a crash cannot silently turn into a second attempt.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
from typing import Any
from urllib.parse import urlsplit

from PIL import Image

from app.errors import NonRetryableError
from app.models import GenerateMessage


_RECEIPT_SCHEMA = "bean.temp_ai_beta.jimeng_canary_receipt.v1"
_RECEIPT_FILENAME = "jimeng-fixed-fixture-canary-v1.jsonl"
_SEEDREAM_RECEIPT_SCHEMA = "bean.temp_ai_beta.seedream_canary_receipt.v2"
_SEEDREAM_RECEIPT_FILENAME = "seedream-fixed-fixture-canary-v2.jsonl"
_SAFE_MODE = frozenset({"person", "cat", "dog"})
_FIXED_FIXTURE_SHA256 = (
    "554ebba0107bff88cc86a53749967ea3e5f7110eaabafe044b58784fb6339db2"
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _json_line(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )


def _verify_fixed_fixture(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_048_576:
        raise NonRetryableError("CANARY_FIXTURE_INVALID")
    value = path.read_bytes()
    if hashlib.sha256(value).hexdigest() != _FIXED_FIXTURE_SHA256:
        raise NonRetryableError("CANARY_FIXTURE_INVALID")
    return value


def _claim_receipt(path: Path, claim: dict[str, Any]) -> int:
    parent = path.parent
    if parent.is_symlink() or not parent.is_dir():
        raise NonRetryableError("CANARY_RECEIPT_DIRECTORY_INVALID")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(str(path), flags, 0o600)
    try:
        os.write(fd, _json_line(claim))
        os.fsync(fd)
    except Exception:
        os.close(fd)
        raise
    return fd


def _append_receipt(fd: int, event: dict[str, Any]) -> None:
    os.write(fd, _json_line(event))
    os.fsync(fd)


def _terminal_failure(
    adapter,
    error: Exception,
    *,
    source_uploaded: bool,
    schema: str = _RECEIPT_SCHEMA,
    result_fetched: bool = False,
) -> dict[str, Any]:
    normalized = adapter.normalize_error(error)
    return {
        "schemaVersion": schema,
        "event": "TERMINAL",
        "status": "FAILED",
        "errorCode": normalized["code"],
        "completedAt": _now(),
        "sourceUploaded": source_uploaded,
        "resultFetched": result_fetched,
        "callbackSent": False,
    }


def run_jimeng_canary(
    *,
    config,
    adapter,
    storage,
    fixture_file: Path,
    receipt_path: Path,
    model_key: str = "jimeng-t2i-v40",
    mode: str = "cat",
) -> dict[str, Any]:
    """Run at most one paid submit for ``receipt_path``.

    The returned dictionary is safe for stdout. It never contains a source or
    result URL, provider job id, response body, prompt, or credential.
    """
    if mode not in _SAFE_MODE or not re.fullmatch(r"[a-z0-9-]{1,80}", model_key):
        raise NonRetryableError("CANARY_ARGUMENT_INVALID")
    fixture_bytes = _verify_fixed_fixture(fixture_file)
    ledger_parent = Path(config.service.temp_beta_ledger_path).resolve().parent
    receipt_candidate = receipt_path.resolve()
    if (
        receipt_candidate.parent != ledger_parent
        or receipt_candidate.name != _RECEIPT_FILENAME
    ):
        raise NonRetryableError("CANARY_RECEIPT_PATH_INVALID")
    model, provider = config.get_model_with_provider(model_key)
    if provider.type != "jimeng" or provider.name != "jimeng":
        raise NonRetryableError("CANARY_ROUTE_INVALID")
    health = adapter.health_check(provider)
    if not health.get("enabled") or not health.get("configured"):
        raise NonRetryableError("PROVIDER_AUTH_FAILED")
    if not adapter.supports_capability("image_to_image", model, provider):
        raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")
    if not adapter.supports_capability("asynchronous", model, provider):
        raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")
    cost = adapter.estimate_cost(model, provider)
    if cost.get("amount") is None:
        raise NonRetryableError("CANARY_COST_NOT_CONFIGURED")

    message = GenerateMessage(
        taskId="fixed_non_user_canary",
        imageUrl="",
        style=mode,
        mode=mode,
        providerKey=provider.name,
        modelKey=model.key,
        resultKind="AI_DESIGN_PREVIEW",
        pipelineProfile="TEMP_EXTERNAL_API_BETA_V1",
    )
    adapter.validate_request_capabilities(
        message,
        model,
        provider,
        source_present=True,
    )

    claim = {
        "schemaVersion": _RECEIPT_SCHEMA,
        "event": "CLAIMED",
        "status": "ATTEMPTED",
        "provider": provider.name,
        "model": model.key,
        "claimedAt": _now(),
        "maximumSubmissions": 1,
        "sourceFixtureSha256": _FIXED_FIXTURE_SHA256,
        "sourceUploaded": False,
        "resultFetched": False,
        "callbackSent": False,
    }
    try:
        fd = _claim_receipt(receipt_path, claim)
    except FileExistsError as exc:
        raise NonRetryableError("CANARY_ALREADY_ATTEMPTED") from exc

    source_uploaded = False
    try:
        stored_source = storage.upload_png(
            message.taskId,
            fixture_bytes,
            variant="beta-source",
        )
        parsed_source = urlsplit(str(stored_source.url or ""))
        if (
            parsed_source.scheme != "https"
            or not parsed_source.hostname
            or parsed_source.username is not None
            or parsed_source.password is not None
            or parsed_source.port not in (None, 443)
        ):
            raise NonRetryableError("CANARY_SOURCE_URL_INVALID")
        source_uploaded = True
        routed_message = message.model_copy(update={"imageUrl": stored_source.url})
        job = adapter.submit(routed_message, model, provider, source_bytes=None)
        job = adapter.poll(job, model, provider)
        result_url = str(job.extra.get("url") or "").strip()
        parsed = urlsplit(result_url)
        if (
            job.status != "SUCCEEDED"
            or parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.port not in (None, 443)
        ):
            raise NonRetryableError("PROVIDER_EMPTY_RESULT")
        hostname = parsed.hostname.lower()
        terminal = {
            "schemaVersion": _RECEIPT_SCHEMA,
            "event": "TERMINAL",
            "status": "SUCCEEDED",
            "provider": provider.name,
            "model": model.key,
            "completedAt": _now(),
            "sourceUploaded": True,
            "resultHostname": hostname,
            "resultFetched": False,
            "callbackSent": False,
        }
        _append_receipt(fd, terminal)
        return terminal
    except Exception as exc:
        terminal = _terminal_failure(
            adapter,
            exc,
            source_uploaded=source_uploaded,
        )
        _append_receipt(fd, terminal)
        return terminal
    finally:
        os.close(fd)


def run_seedream_canary(
    *,
    config,
    adapter,
    storage,
    fixture_file: Path,
    receipt_path: Path,
    model_key: str = "seedream-4-5",
    mode: str = "cat",
) -> dict[str, Any]:
    """Run at most one paid Ark submit with a private fixed source and inline result.

    The receipt is claimed before submission.  No source URL, result image,
    provider response, job identifier, prompt, or credential is persisted or
    returned.
    """
    if mode not in _SAFE_MODE or not re.fullmatch(r"[a-z0-9-]{1,80}", model_key):
        raise NonRetryableError("CANARY_ARGUMENT_INVALID")
    fixture_bytes = _verify_fixed_fixture(fixture_file)
    from app.beta_images import normalize_image

    normalized_fixture = normalize_image(fixture_bytes, config.download)
    # PNG normalization can expand a small compressed input. Reject before the
    # private source upload and, critically, before the billable Ark submit.
    if len(normalized_fixture) > config.download.max_bytes:
        raise NonRetryableError("IMAGE_TOO_LARGE")
    ledger_parent = Path(config.service.temp_beta_ledger_path).resolve().parent
    receipt_candidate = receipt_path.resolve()
    if (
        receipt_candidate.parent != ledger_parent
        or receipt_candidate.name != _SEEDREAM_RECEIPT_FILENAME
    ):
        raise NonRetryableError("CANARY_RECEIPT_PATH_INVALID")
    model, provider = config.get_model_with_provider(model_key)
    if provider.type != "seedream" or provider.name != "seedream":
        raise NonRetryableError("CANARY_ROUTE_INVALID")
    health = adapter.health_check(provider)
    if not health.get("enabled") or not health.get("configured"):
        raise NonRetryableError("PROVIDER_AUTH_FAILED")
    if not adapter.supports_capability("image_to_image", model, provider):
        raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")
    if not adapter.supports_capability("synchronous", model, provider):
        raise NonRetryableError("PROVIDER_CAPABILITY_UNSUPPORTED")
    cost = adapter.estimate_cost(model, provider)
    if cost.get("amount") is None:
        raise NonRetryableError("CANARY_COST_NOT_CONFIGURED")
    started = time.monotonic()

    message = GenerateMessage(
        taskId="fixed_non_user_canary",
        imageUrl="",
        style=mode,
        mode=mode,
        providerKey=provider.name,
        modelKey=model.key,
        resultKind="AI_DESIGN_PREVIEW",
        pipelineProfile="TEMP_EXTERNAL_API_BETA_V1",
    )
    adapter.validate_request_capabilities(
        message,
        model,
        provider,
        source_present=True,
    )
    claim = {
        "schemaVersion": _SEEDREAM_RECEIPT_SCHEMA,
        "event": "CLAIMED",
        "status": "ATTEMPTED",
        "provider": provider.name,
        "model": model.key,
        "claimedAt": _now(),
        "maximumSubmissions": 1,
        "sourceFixtureSha256": _FIXED_FIXTURE_SHA256,
        "sourceUploaded": False,
        "resultFetched": False,
        "callbackSent": False,
    }
    try:
        fd = _claim_receipt(receipt_path, claim)
    except FileExistsError as exc:
        raise NonRetryableError("CANARY_ALREADY_ATTEMPTED") from exc

    source_uploaded = False
    result_fetched = False
    try:
        task_timeout = min(
            300.0,
            max(1.0, float(config.service.task_timeout_seconds)),
        )
        deadline_epoch = time.time() + task_timeout
        stored_source = storage.upload_png(
            message.taskId,
            normalized_fixture,
            variant="beta-source",
        )
        parsed_source = urlsplit(str(stored_source.url or ""))
        if (
            parsed_source.scheme != "https"
            or not parsed_source.hostname
            or parsed_source.username is not None
            or parsed_source.password is not None
            or parsed_source.port not in (None, 443)
        ):
            raise NonRetryableError("CANARY_SOURCE_URL_INVALID")
        source_uploaded = True
        routed_message = message.model_copy(update={"imageUrl": stored_source.url})
        job = adapter.submit(
            routed_message,
            model,
            provider,
            source_bytes=normalized_fixture,
            deadline_epoch=deadline_epoch,
        )
        job = adapter.poll(
            job,
            model,
            provider,
            deadline_epoch=deadline_epoch,
        )
        result = adapter.fetch_result(
            job,
            model,
            provider,
            deadline_epoch=deadline_epoch,
        )
        result_fetched = True
        if job.status != "SUCCEEDED" or not result or len(result) > config.download.max_bytes:
            raise NonRetryableError("PROVIDER_EMPTY_RESULT")
        try:
            with Image.open(io.BytesIO(result)) as image:
                image.load()
                width, height = image.size
        except (OSError, ValueError) as exc:
            raise NonRetryableError("PROVIDER_EMPTY_RESULT") from exc
        if width <= 0 or height <= 0:
            raise NonRetryableError("PROVIDER_EMPTY_RESULT")
        duration_ms = max(0, int((time.monotonic() - started) * 1000))
        terminal = {
            "schemaVersion": _SEEDREAM_RECEIPT_SCHEMA,
            "event": "TERMINAL",
            "status": "SUCCEEDED",
            "provider": provider.name,
            "model": model.key,
            "completedAt": _now(),
            "sourceUploaded": True,
            "resultFetched": True,
            "callbackSent": False,
            "durationMs": duration_ms,
            "success": True,
            "estimatedCost": cost["amount"],
            "currency": cost.get("currency"),
            "outputSha256": hashlib.sha256(result).hexdigest(),
            "width": width,
            "height": height,
        }
        _append_receipt(fd, terminal)
        return terminal
    except Exception as exc:
        terminal = _terminal_failure(
            adapter,
            exc,
            source_uploaded=source_uploaded,
            schema=_SEEDREAM_RECEIPT_SCHEMA,
            result_fetched=result_fetched,
        )
        terminal.update(
            {
                "durationMs": max(0, int((time.monotonic() - started) * 1000)),
                "success": False,
                "provider": provider.name,
                "model": model.key,
                "estimatedCost": cost["amount"],
                "currency": cost.get("currency"),
            }
        )
        _append_receipt(fd, terminal)
        return terminal
    finally:
        os.close(fd)
