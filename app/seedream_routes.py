"""Finite historical Seedream binding, not discovery or a current API catalog.

Only the already-supported 4.5 contract is recorded here. No current pricing,
new model capabilities, rollout gates, or task identity are inferred from it.
Legacy internal ``generate`` tooling keeps its separate configurable contract.
"""
from __future__ import annotations

from dataclasses import dataclass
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

SEEDREAM_ROUTES: Mapping[str, SeedreamRoute] = MappingProxyType({
    OLD_SEEDREAM_ROUTE.alias: OLD_SEEDREAM_ROUTE,
})


def seedream_route(alias: str | None) -> SeedreamRoute:
    """Resolve an exact explicit old alias; never default, normalize or discover."""
    if not isinstance(alias, str) or alias not in SEEDREAM_ROUTES:
        raise NonRetryableError("ROUTE_MISMATCH")
    return SEEDREAM_ROUTES[alias]
