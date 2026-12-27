"""Versioned one-image Seedream contracts. A task never follows a new default."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import re
from types import MappingProxyType
from typing import Mapping

from app.errors import NonRetryableError


@dataclass(frozen=True, slots=True)
class SeedreamRoute:
    alias: str
    remote_model: str
    provider_type: str
    base_url: str
    pipeline_profile: str
    default_size: str
    allowed_sizes: frozenset[str]
    response_format: str
    sequential_image_generation: str
    stream: bool
    target_axis: int
    min_pixels: int
    max_pixels: int
    max_aspect_ratio: int

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/images/generations"


OLD_SEEDREAM_ROUTE = SeedreamRoute(
    alias="seedream-4-5",
    remote_model="doubao-seedream-4-5-251128",
    provider_type="seedream",
    base_url="https://ark.cn-beijing.volces.com/api/v3",
    pipeline_profile="TEMP_EXTERNAL_API_BETA_V1",
    default_size="2K",
    allowed_sizes=frozenset(("1K", "2K", "4K")),
    response_format="b64_json",
    sequential_image_generation="disabled",
    stream=False,
    target_axis=2048,
    min_pixels=3686400,
    max_pixels=16777216,
    max_aspect_ratio=16,
)

PRO_SEEDREAM_ROUTE = SeedreamRoute(
    alias="seedream-5-0-pro",
    remote_model="doubao-seedream-5-0-pro-260628",
    provider_type="seedream",
    base_url=OLD_SEEDREAM_ROUTE.base_url,
    pipeline_profile=OLD_SEEDREAM_ROUTE.pipeline_profile,
    default_size="1.5K",
    allowed_sizes=frozenset(("1.5K",)),
    response_format="b64_json",
    sequential_image_generation="disabled",
    stream=False,
    target_axis=1536,
    min_pixels=921600,
    # One reference, one image. Cap dimensions at the approved lower tariff.
    max_pixels=2610000,
    max_aspect_ratio=16,
)

SEEDREAM_ROUTES: Mapping[str, SeedreamRoute] = MappingProxyType({
    OLD_SEEDREAM_ROUTE.alias: OLD_SEEDREAM_ROUTE,
    PRO_SEEDREAM_ROUTE.alias: PRO_SEEDREAM_ROUTE,
})


def seedream_route(alias: str | None) -> SeedreamRoute:
    """Resolve an versioned explicit alias; never default, normalize or discover."""
    if not isinstance(alias, str) or alias not in SEEDREAM_ROUTES:
        raise NonRetryableError("ROUTE_MISMATCH")
    return SEEDREAM_ROUTES[alias]


def _now() -> datetime:
    return datetime.now(timezone.utc)


def require_window(route: SeedreamRoute, extra: dict) -> None:
    if route is OLD_SEEDREAM_ROUTE:
        end = datetime(2026, 11, 24, 6, tzinfo=timezone.utc)
    elif route is PRO_SEEDREAM_ROUTE:
        # This deadline comes from the operator's approval, not a guessed vendor EOS.
        raw = extra.get("window_end")
        if not isinstance(raw, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", raw):
            raise NonRetryableError("PROVIDER_DISABLED")
        try:
            end = datetime.fromisoformat(raw[:-1] + "+00:00")
        except ValueError:
            raise NonRetryableError("PROVIDER_DISABLED") from None
        try:
            estimate = Decimal(str(extra.get("estimated_cost")))
            if (extra.get("currency") != "CNY" or estimate != Decimal("0.30")
                    or extra.get("size", route.default_size) != route.default_size
                    or extra.get("response_format", route.response_format) != route.response_format
                    or extra.get("sequential_image_generation", "disabled") != "disabled"):
                raise NonRetryableError("ROUTE_MISMATCH")
        except InvalidOperation:
            raise NonRetryableError("ROUTE_MISMATCH") from None
    else:
        raise NonRetryableError("ROUTE_MISMATCH")
    if _now() >= end:
        raise NonRetryableError("PROVIDER_DISABLED")
