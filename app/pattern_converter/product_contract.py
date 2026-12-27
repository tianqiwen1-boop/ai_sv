from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np

from app.pattern_converter.models import PatternResult
from app.pattern_converter.palette import (
    MARD291_BUNDLED_SHA256,
    MARD291_REFERENCE_SHA256,
    MardPalette,
)
from app.pattern_converter.render import render_products


CPU_PATTERN_RESULT_VERSION = "CPU_PATTERN_RESULT_V1"
CPU_PATTERN_GRID_HASH_VERSION = "CPU_PATTERN_GRID_V1"
MARD291_PALETTE_ID = "MARD291"
_MARD_CODE = re.compile(r"^([A-Z]+)([0-9]+)$")
_MIN_AXIS = 8
_MAX_AXIS = 160


class PatternContractError(ValueError):
    """Raised when a logical grid cannot be safely sent to the product backend."""


def product_mard_code(source_code: str) -> str:
    """Convert reference codes such as A01/H01 to product IDs A1/H1."""

    match = _MARD_CODE.fullmatch(str(source_code))
    if match is None:
        raise PatternContractError(f"invalid MARD source code: {source_code!r}")
    prefix, number = match.groups()
    return f"{prefix}{int(number)}"


def canonical_grid_bytes(code_grid: tuple[tuple[str | None, ...], ...]) -> bytes:
    height = len(code_grid)
    width = len(code_grid[0]) if height else 0
    if not 1 <= width <= _MAX_AXIS or not 1 <= height <= _MAX_AXIS:
        raise PatternContractError("hash grid dimensions must be within 1..160")
    if any(len(row) != width for row in code_grid):
        raise PatternContractError("grid rows must all have the declared width")
    lines = [CPU_PATTERN_GRID_HASH_VERSION, f"{width}x{height}"]
    lines.extend(
        ",".join("-" if code is None else product_mard_code(code) for code in row)
        for row in code_grid
    )
    return ("\n".join(lines) + "\n").encode("utf-8")


def build_pattern_result_payload(
    result: PatternResult,
    palette: MardPalette,
    *,
    mirror_applied: bool = False,
) -> dict[str, Any]:
    """Build the authoritative V1 callback payload without palette remapping."""

    if palette.source_sha256 != MARD291_BUNDLED_SHA256:
        raise PatternContractError("product callback requires the pinned bundled MARD291 snapshot")
    if len(result.code_grid) != result.grid_height or any(
        len(row) != result.grid_width for row in result.code_grid
    ):
        raise PatternContractError("PatternResult dimensions do not match code_grid")
    if not _MIN_AXIS <= result.grid_width <= _MAX_AXIS or not _MIN_AXIS <= result.grid_height <= _MAX_AXIS:
        raise PatternContractError("product grid dimensions must be within 8..160")
    by_code = {color.code: color for color in palette.colors}
    mapped: list[list[dict[str, Any]]] = []
    for row in result.code_grid:
        mapped_row: list[dict[str, Any]] = []
        for source_code in row:
            if source_code is None:
                mapped_row.append(
                    {
                        "id": "ERASE",
                        "name": "Transparent",
                        "hex": "#ffffff",
                        "r": 255,
                        "g": 255,
                        "b": 255,
                        "isExternal": True,
                    }
                )
                continue
            color = by_code.get(source_code)
            if color is None:
                raise PatternContractError(f"grid references unknown MARD code: {source_code}")
            product_code = product_mard_code(color.code)
            mapped_row.append(
                {
                    "id": product_code,
                    "name": product_code,
                    "hex": color.hex_code,
                    "r": color.rgb[0],
                    "g": color.rgb[1],
                    "b": color.rgb[2],
                    "isExternal": False,
                }
            )
        mapped.append(mapped_row)
    canonical = canonical_grid_bytes(result.code_grid)
    return {
        "contractVersion": CPU_PATTERN_RESULT_VERSION,
        "paletteId": MARD291_PALETTE_ID,
        "paletteSha256": MARD291_REFERENCE_SHA256,
        "gridHashVersion": CPU_PATTERN_GRID_HASH_VERSION,
        "width": result.grid_width,
        "height": result.grid_height,
        "mirrorApplied": bool(mirror_applied),
        "gridSha256": hashlib.sha256(canonical).hexdigest(),
        "mappedPixelData": mapped,
    }


def mirror_pattern_result(result: PatternResult) -> PatternResult:
    """Mirror a compiled logical grid exactly once, before callback hashing."""

    logical = np.ascontiguousarray(result.logical_rgba[:, ::-1])
    code_grid = tuple(tuple(reversed(row)) for row in result.code_grid)
    cell_pixels = int(result.metrics.get("render_cell_pixels") or max(8, min(24, 768 // result.long_axis)))
    sprite_png, transparent_png, light_grid_png = render_products(logical, cell_pixels)
    metrics = dict(result.metrics)
    metrics["mirror_applied"] = True
    return PatternResult(
        logical_rgba=logical,
        code_grid=code_grid,
        grid_width=result.grid_width,
        grid_height=result.grid_height,
        long_axis=result.long_axis,
        sprite_png=sprite_png,
        transparent_png=transparent_png,
        light_grid_png=light_grid_png,
        metrics=metrics,
    )


__all__ = [
    "CPU_PATTERN_GRID_HASH_VERSION",
    "CPU_PATTERN_RESULT_VERSION",
    "MARD291_PALETTE_ID",
    "PatternContractError",
    "build_pattern_result_payload",
    "canonical_grid_bytes",
    "mirror_pattern_result",
    "product_mard_code",
]
