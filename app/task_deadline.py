"""Fail-closed absolute task deadline used before paid provider operations."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
import time

from app.errors import NonRetryableError


_LEGACY_JAVA_ZONE = timezone(timedelta(hours=8), name="Asia/Shanghai")
_MAX_TASK_TIMEOUT_SECONDS = 24 * 60 * 60


def remaining_budget_seconds(
    deadline_epoch: float | None,
    *,
    now_epoch: float | None = None,
) -> float:
    if deadline_epoch is None:
        return float("inf")
    now = time.time() if now_epoch is None else float(now_epoch)
    try:
        remaining = float(deadline_epoch) - now
    except (TypeError, ValueError) as exc:
        raise NonRetryableError("TASK_DEADLINE_INVALID") from exc
    if not math.isfinite(remaining) or remaining <= 0:
        raise NonRetryableError("TASK_EXPIRED")
    return remaining


def _parse_timestamp(value: object, *, allow_legacy_naive: bool) -> float:
    if not isinstance(value, str) or not value.strip():
        raise NonRetryableError("TASK_DEADLINE_INVALID")
    text = value.strip()
    normalized = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise NonRetryableError("TASK_DEADLINE_INVALID") from exc
    if parsed.tzinfo is None:
        if not allow_legacy_naive:
            raise NonRetryableError("TASK_DEADLINE_INVALID")
        # Java historically emitted `yyyy-MM-dd HH:mm:ss`. The product's
        # configured business/Jackson zone is Asia/Shanghai.
        parsed = parsed.replace(tzinfo=_LEGACY_JAVA_ZONE)
    timestamp = parsed.astimezone(timezone.utc).timestamp()
    if not math.isfinite(timestamp):
        raise NonRetryableError("TASK_DEADLINE_INVALID")
    return timestamp


@dataclass(frozen=True)
class TaskDeadline:
    expires_at_epoch: float

    @classmethod
    def from_message(
        cls,
        message: object,
        task_timeout_seconds: int | float,
        *,
        now_epoch: float | None = None,
    ) -> "TaskDeadline":
        try:
            timeout = float(task_timeout_seconds)
        except (TypeError, ValueError) as exc:
            raise NonRetryableError("TASK_DEADLINE_INVALID") from exc
        if not math.isfinite(timeout) or timeout < 1 or timeout > _MAX_TASK_TIMEOUT_SECONDS:
            raise NonRetryableError("TASK_DEADLINE_INVALID")

        created = _parse_timestamp(getattr(message, "createdAt", None), allow_legacy_naive=True)
        derived = created + timeout
        explicit_value = getattr(message, "expiresAt", None)
        if explicit_value is None or (isinstance(explicit_value, str) and not explicit_value.strip()):
            effective = derived
        else:
            explicit = _parse_timestamp(explicit_value, allow_legacy_naive=False)
            # An explicit deadline can shorten a task but can never extend the
            # server timeout derived from its immutable creation time.
            effective = min(explicit, derived)

        now = time.time() if now_epoch is None else float(now_epoch)
        if not math.isfinite(now):
            raise NonRetryableError("TASK_DEADLINE_INVALID")
        # Bound future-skewed timestamps as a final defense. This never extends
        # an ordinary Java deadline.
        effective = min(effective, now + timeout)
        return cls(effective)

    def remaining_seconds(self, *, now_epoch: float | None = None) -> float:
        now = time.time() if now_epoch is None else float(now_epoch)
        return self.expires_at_epoch - now

    def require_active(self, *, now_epoch: float | None = None) -> float:
        return remaining_budget_seconds(
            self.expires_at_epoch,
            now_epoch=now_epoch,
        )
