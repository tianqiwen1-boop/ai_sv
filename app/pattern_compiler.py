"""Authenticated, bounded client for the single Java pattern conversion core.

No image algorithm, Provider resubmission, retry loop or background executor lives here.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from urllib.parse import urlsplit, urlunsplit

import requests
from urllib3.exceptions import TimeoutError as Urllib3TimeoutError

from app.task_deadline import remaining_budget_seconds

_TASK_ID = re.compile(r"[A-Za-z0-9_-]{1,100}")
_SHA256 = re.compile(r"[a-f0-9]{64}")
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_AUTO_PATTERN_AXES = frozenset((32, 40, 48, 64, 80, 96, 128))
_CRAFT_PATTERN_AXES = frozenset((32, 40, 48, 64))
_CONTINUOUS_MIN_AXIS = 24
_CONTINUOUS_MAX_AXIS = 128
logger = logging.getLogger(__name__)
_RESULT_FIELDS = ("contractVersion", "patternKind", "paletteId", "paletteSha256",
                           "gridHashVersion", "width", "height", "gridSha256", "mirrorApplied",
                           "mappedPixelData")


class PatternCompileUnavailable(RuntimeError):
    pass


class PatternCompileTimeout(PatternCompileUnavailable):
    pass


def _transport_timed_out(error: BaseException) -> bool:
    """Recognize wrapped socket timeouts without examining secret-bearing text."""
    pending, seen = [error], set()
    while pending and len(seen) < 16:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, (requests.Timeout, TimeoutError, Urllib3TimeoutError)):
            return True
        # requests wraps write timeouts as ConnectionError(ProtocolError(...,
        # TimeoutError(...))). urllib3 retry failures can also store .reason.
        nested = (current.__cause__, current.__context__, getattr(current, "reason", None), *current.args)
        pending.extend(value for value in nested if isinstance(value, BaseException))
    return False


def compiler_endpoint(config, task_id: str) -> str:
    """Derive the only permitted compiler URL from the trusted callback endpoint."""
    if not _TASK_ID.fullmatch(task_id):
        raise PatternCompileUnavailable("PATTERN_TASK_ID_INVALID")
    try:
        parsed = urlsplit(config.callback_url)
        port = parsed.port
    except (ValueError, TypeError):
        raise PatternCompileUnavailable("PATTERN_COMPILER_ENDPOINT_INVALID") from None
    local_http = (config.temp_beta_local_mode and parsed.scheme == "http"
                  and parsed.hostname in {"localhost", "127.0.0.1", "::1"})
    if (not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path != "/api/ai/task/callback"
            or (parsed.scheme != "https" and not local_http)
            or (port is not None and not 1 <= port <= 65535)
            or any(c.isspace() for c in config.callback_url)):
        raise PatternCompileUnavailable("PATTERN_COMPILER_ENDPOINT_INVALID")
    return urlunsplit((parsed.scheme, parsed.netloc, f"/api/ai/task/{task_id}/pattern/compile", "", ""))


def _validate_result(value, axis):
    if not isinstance(value, dict):
        raise PatternCompileUnavailable("PATTERN_COMPILER_RESPONSE_INVALID")
    width, height = value.get("width"), value.get("height")
    grid = value.get("mappedPixelData")
    automatic_axes = _CRAFT_PATTERN_AXES if axis == -1 else _AUTO_PATTERN_AXES
    dimensions_valid = (
        type(width) is int and type(height) is int
        and ((1 <= width <= _CONTINUOUS_MAX_AXIS and 1 <= height <= _CONTINUOUS_MAX_AXIS
              and _CONTINUOUS_MIN_AXIS <= max(width, height) <= _CONTINUOUS_MAX_AXIS)
             if axis == -2 else (1 <= width <= max(automatic_axes) and 1 <= height <= max(automatic_axes)
              and max(width, height) in automatic_axes)
             if axis in {-1, 0} else (8 <= width <= axis and 8 <= height <= axis and max(width, height) == axis))
    )
    valid = (
        value.get("contractVersion") == "CPU_PATTERN_RESULT_V1"
        and value.get("patternKind") == "EXPERIENCE_PATTERN"
        and value.get("paletteId") == "MARD291"
        and value.get("gridHashVersion") == "CPU_PATTERN_GRID_V1"
        and value.get("mirrorApplied") is False
        and dimensions_valid
        and all(isinstance(value.get(k), str) and _SHA256.fullmatch(value[k])
                for k in ("paletteSha256", "gridSha256"))
        and isinstance(grid, list) and len(grid) == height
        and all(isinstance(row, list) and len(row) == width
                and all(isinstance(cell, dict) for cell in row) for row in grid)
    )
    if not valid:
        raise PatternCompileUnavailable("PATTERN_COMPILER_RESPONSE_INVALID")
    result = {key: value[key] for key in _RESULT_FIELDS}
    if axis == -2:
        source_width, source_height = value.get("sourceWidth"), value.get("sourceHeight")
        if (type(source_width) is not int or type(source_height) is not int
                or source_width <= 0 or source_height <= 0):
            raise PatternCompileUnavailable("PATTERN_COMPILER_RESPONSE_INVALID")
        source_axis, selected_axis = max(source_width, source_height), max(width, height)
        # Positive integer arithmetic matches Java Math.round, including exact half ties.
        expected_width = max(1, (2 * selected_axis * source_width + source_axis) // (2 * source_axis))
        expected_height = max(1, (2 * selected_axis * source_height + source_axis) // (2 * source_axis))
        if (width, height) != (expected_width, expected_height):
            raise PatternCompileUnavailable("PATTERN_COMPILER_RESPONSE_INVALID")
        result.update(sourceWidth=source_width, sourceHeight=source_height)
    if axis in {-2, -1, 0}:
        modes = {-2: ("AUTO_CONTINUOUS_V3", "CONTINUOUS_GRID_V3"),
                 -1: ("AUTO_CRAFT_V2", "CRAFT_GRID_V2"), 0: ("AUTO_DETAIL_V1", "ADAPTIVE_GRID_V1")}
        optional = {"sizingMode": modes[axis][0],
                    "sizingPolicyVersion": modes[axis][1],
                    "longAxis": max(width, height)}
        for key, expected in optional.items():
            if axis in {-2, -1} and key not in value:
                raise PatternCompileUnavailable("PATTERN_COMPILER_RESPONSE_INVALID")
            if key in value:
                if value[key] != expected or (key == "longAxis" and type(value[key]) is not int):
                    raise PatternCompileUnavailable("PATTERN_COMPILER_RESPONSE_INVALID")
                result[key] = value[key]
    return result


class JavaPatternCompiler:
    def __init__(self, config):
        self._config = config

    def compile(self, task_id: str, source: bytes, axis: int, *, deadline_epoch: float) -> dict:
        if (self._config.temp_beta_pattern_engine != "JAVA_STABLE_V1"
                or type(axis) is not int or axis not in {-2, -1, 0, 32, 40, 48}):
            raise PatternCompileUnavailable("PATTERN_COMPILER_CONFIG_INVALID")
        if not source or len(source) > 10485760 or not self._config.callback_token:
            raise PatternCompileUnavailable("PATTERN_COMPILER_INPUT_INVALID")
        url = compiler_endpoint(self._config, task_id)
        budget = min(float(self._config.temp_beta_pattern_timeout_seconds),
                     remaining_budget_seconds(deadline_epoch))
        if budget <= 0:
            raise PatternCompileTimeout("PATTERN_TIMEOUT")
        # requests uses the connection socket timeout while writing multipart.
        # The deployed 35s budget therefore gives a 15s upload window and 20s
        # read window for Java. A shorter remaining task budget tightens both.
        connect_budget = min(15.0, max(0.001, budget / 2.0))
        read_budget = max(0.001, budget - connect_budget)
        started = time.monotonic()
        session = requests.Session()
        session.trust_env = False
        try:
            with session.post(
                url, headers={"X-AI-Service-Token": self._config.callback_token},
                files={"file": ("pattern-source.png", source, "image/png")},
                data={"sourceSha256": hashlib.sha256(source).hexdigest()},
                timeout=(connect_budget, read_budget), stream=True, allow_redirects=False,
            ) as response:
                if response.status_code != 200:
                    raise PatternCompileUnavailable("PATTERN_COMPILER_HTTP_FAILED")
                length = response.headers.get("Content-Length")
                if length is not None and (not length.isdigit() or int(length) > _MAX_RESPONSE_BYTES):
                    raise PatternCompileUnavailable("PATTERN_COMPILER_RESPONSE_INVALID")
                body = bytearray()
                for chunk in response.iter_content(1024):
                    remaining_budget_seconds(deadline_epoch)
                    if time.monotonic() - started > budget:
                        raise PatternCompileTimeout("PATTERN_TIMEOUT")
                    body.extend(chunk)
                    if len(body) > _MAX_RESPONSE_BYTES:
                        raise PatternCompileUnavailable("PATTERN_COMPILER_RESPONSE_INVALID")
                envelope = json.loads(body)
                if not isinstance(envelope, dict) or type(envelope.get("code")) is not int or envelope["code"] != 0:
                    raise PatternCompileUnavailable("PATTERN_COMPILER_REJECTED")
                result = _validate_result(envelope.get("data"), axis)
                remaining_budget_seconds(deadline_epoch)
                return result
        except requests.Timeout:
            raise PatternCompileTimeout("PATTERN_TIMEOUT") from None
        except requests.RequestException as exc:
            timed_out = _transport_timed_out(exc)
            logger.warning("pattern compiler transport failure taskId=%s errorClass=%s timeout=%s",
                           task_id, type(exc).__name__, timed_out)
            if timed_out:
                raise PatternCompileTimeout("PATTERN_TIMEOUT") from None
            raise PatternCompileUnavailable("PATTERN_COMPILER_UNAVAILABLE") from None
        except (ValueError, TypeError):
            raise PatternCompileUnavailable("PATTERN_COMPILER_UNAVAILABLE") from None
        finally:
            session.close()
