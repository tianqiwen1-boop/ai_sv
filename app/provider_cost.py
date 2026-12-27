"""Versioned provider budget evidence, never a customer debit or an invoice."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_CEILING
import hashlib
import json

from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

from app.errors import NonRetryableError


class ProviderCostSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schemaVersion: Literal["PROVIDER_COST_V1"] = "PROVIDER_COST_V1"
    estimatedAmountMicros: int | None = Field(default=None, ge=0, le=10_000_000_000, strict=True)
    currency: Literal["CNY", "USD"]
    rateVersion: str = Field(pattern=r"^estimate-sha256:[a-f0-9]{64}$")
    basis: Literal["CONFIGURED_BUDGET_NOT_INVOICE", "MOCK_NO_REMOTE_CALLS", "UNKNOWN"]


def freeze_provider_cost(estimate: dict, *, mock: bool = False) -> ProviderCostSnapshot:
    """Round a configured estimate upward to micros; unknown is not zero.

    Only allowlisted accounting fields leave this boundary. Provider config,
    keys, arbitrary basis strings and request data cannot enter the snapshot.
    """
    currency = estimate.get("currency", "CNY")
    if currency not in {"CNY", "USD"}:
        raise NonRetryableError("PROVIDER_UNAVAILABLE")
    raw = estimate.get("amount")
    micros = None
    if raw is not None:
        try:
            if isinstance(raw, bool):
                raise ValueError()
            amount = Decimal(str(raw))
            if not amount.is_finite() or amount < 0 or amount > 10000:
                raise ValueError()
            micros = int((amount * 1_000_000).to_integral_value(rounding=ROUND_CEILING))
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise NonRetryableError("PROVIDER_UNAVAILABLE") from exc
    if mock and micros != 0:
        raise NonRetryableError("PROVIDER_UNAVAILABLE")
    basis = "MOCK_NO_REMOTE_CALLS" if mock else (
        "UNKNOWN" if micros is None else "CONFIGURED_BUDGET_NOT_INVOICE"
    )
    fields = {"estimatedAmountMicros": micros, "currency": currency, "basis": basis}
    digest = hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return ProviderCostSnapshot(**fields, rateVersion="estimate-sha256:" + digest)
