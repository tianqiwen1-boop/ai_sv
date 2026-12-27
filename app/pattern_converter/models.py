from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np


class PatternConversionError(ValueError):
    """Raised when an input cannot be converted without guessing destructively."""


@dataclass(frozen=True)
class ConverterConfig:
    """One deterministic CPU conversion recipe.

    ``long_axis=None`` enables source-driven automatic sizing. Fixed values are
    useful for the product's 32/40/48 choices and for regression tests.
    """

    long_axis: int | None = None
    recipe: Literal["legacy_semantic_v1", "cleanflat_direct_v1"] = "legacy_semantic_v1"
    auto_ladder: tuple[int, ...] = (48, 56, 64, 72, 80)
    minimum_short_axis: int = 16
    region_count: int = 12
    small_region_fraction: float = 0.003
    alpha_coverage_threshold: float = 0.06
    infer_background: bool = True
    preserve_scaled_pixel_art: bool = True
    feature_mode: Literal["off", "mean", "medoid", "center"] = "mean"
    add_one_cell_outline: bool = True
    render_cell_pixels: int | None = None
    max_kmeans_points: int = 160_000

    def validate(self) -> None:
        if self.recipe not in {"legacy_semantic_v1", "cleanflat_direct_v1"}:
            raise PatternConversionError("recipe must be legacy_semantic_v1 or cleanflat_direct_v1")
        if self.long_axis is not None and (self.long_axis < 16 or self.long_axis > 160):
            raise PatternConversionError("long_axis must be within 16..160")
        if not self.auto_ladder or any(value < 16 or value > 160 for value in self.auto_ladder):
            raise PatternConversionError("auto_ladder must contain values within 16..160")
        if tuple(sorted(set(self.auto_ladder))) != self.auto_ladder:
            raise PatternConversionError("auto_ladder must be sorted and unique")
        if self.minimum_short_axis < 8:
            raise PatternConversionError("minimum_short_axis must be at least 8")
        if not 4 <= self.region_count <= 32:
            raise PatternConversionError("region_count must be within 4..32")
        if not 0.0 < self.small_region_fraction < 0.05:
            raise PatternConversionError("small_region_fraction must be within 0..0.05")
        if not 0.0 < self.alpha_coverage_threshold < 0.75:
            raise PatternConversionError("alpha_coverage_threshold must be within 0..0.75")
        if self.render_cell_pixels is not None and not 4 <= self.render_cell_pixels <= 64:
            raise PatternConversionError("render_cell_pixels must be within 4..64")
        if self.feature_mode not in {"off", "mean", "medoid", "center"}:
            raise PatternConversionError("feature_mode must be off, mean, medoid, or center")
        if self.max_kmeans_points < self.region_count:
            raise PatternConversionError("max_kmeans_points is too small")


@dataclass(frozen=True)
class PatternResult:
    logical_rgba: np.ndarray
    code_grid: tuple[tuple[str | None, ...], ...]
    grid_width: int
    grid_height: int
    long_axis: int
    sprite_png: bytes
    transparent_png: bytes
    light_grid_png: bytes
    metrics: dict[str, Any] = field(default_factory=dict)
