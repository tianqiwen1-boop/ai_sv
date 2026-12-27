from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from app.pattern_converter.models import ConverterConfig, PatternResult
from app.pattern_converter.render import render_products
from app.pattern_converter.source_gate import assess_pattern_source_arrays


@dataclass(frozen=True)
class ScaledPixelGrid:
    block_size: int
    rgb: np.ndarray
    alpha: np.ndarray
    edge_coverage_x: float
    edge_coverage_y: float
    exact_pixel_fraction: float
    reconstruction_mae: float


def detect_scaled_pixel_grid(rgb: np.ndarray, alpha: np.ndarray) -> ScaledPixelGrid | None:
    """Detect an integer nearest-neighbour pixel grid without image-specific rules."""

    source = np.asarray(rgb, dtype=np.uint8)
    opacity = np.asarray(alpha, dtype=np.uint8)
    height, width = source.shape[:2]
    if source.shape != (height, width, 3) or opacity.shape != (height, width):
        return None
    if min(width, height) < 32:
        return None

    rgb_i16 = source.astype(np.int16)
    dx = np.max(np.abs(np.diff(rgb_i16, axis=1)), axis=2).sum(axis=0, dtype=np.float64)
    dy = np.max(np.abs(np.diff(rgb_i16, axis=0)), axis=2).sum(axis=1, dtype=np.float64)
    alpha_i16 = opacity.astype(np.int16)
    dx += np.abs(np.diff(alpha_i16, axis=1)).sum(axis=0, dtype=np.float64)
    dy += np.abs(np.diff(alpha_i16, axis=0)).sum(axis=1, dtype=np.float64)
    total_x, total_y = float(dx.sum()), float(dy.sum())
    if total_x + total_y < float(width + height):
        return None

    max_block = min(48, width // 8, height // 8)
    qualified: list[tuple[int, float, float]] = []
    for block in range(4, max_block + 1):
        if width % block or height % block:
            continue
        boundary_x = np.arange(block - 1, width - 1, block, dtype=np.intp)
        boundary_y = np.arange(block - 1, height - 1, block, dtype=np.intp)
        coverage_x = float(dx[boundary_x].sum() / total_x) if total_x > 0.0 else 1.0
        coverage_y = float(dy[boundary_y].sum() / total_y) if total_y > 0.0 else 1.0
        weighted = (coverage_x * total_x + coverage_y * total_y) / max(total_x + total_y, 1.0)
        if weighted >= 0.84 and min(coverage_x, coverage_y) >= 0.70:
            qualified.append((block, coverage_x, coverage_y))
    if not qualified:
        return None

    # Divisors of the real scale also look exact. The largest candidate whose
    # boundary energy still explains the image is the native rendered cell.
    block, coverage_x, coverage_y = max(qualified, key=lambda item: item[0])
    logical_rgb = np.median(
        source.reshape(height // block, block, width // block, block, 3),
        axis=(1, 3),
    ).astype(np.uint8)
    logical_alpha = np.median(
        opacity.reshape(height // block, block, width // block, block),
        axis=(1, 3),
    ).astype(np.uint8)
    if max(logical_rgb.shape[:2]) > 160:
        return None
    reconstructed = np.repeat(np.repeat(logical_rgb, block, axis=0), block, axis=1)
    pixel_error = np.max(
        np.abs(source.astype(np.int16) - reconstructed.astype(np.int16)),
        axis=2,
    )
    exact_fraction = float(np.mean(pixel_error <= 3))
    reconstruction_mae = float(np.mean(pixel_error))
    if exact_fraction < 0.94 or reconstruction_mae > 5.0:
        return None
    return ScaledPixelGrid(
        block_size=block,
        rgb=logical_rgb,
        alpha=logical_alpha,
        edge_coverage_x=coverage_x,
        edge_coverage_y=coverage_y,
        exact_pixel_fraction=exact_fraction,
        reconstruction_mae=reconstruction_mae,
    )


def try_convert_scaled_pixel_art(
    rgb: np.ndarray,
    alpha: np.ndarray,
    *,
    palette: Any,
    config: ConverterConfig,
) -> PatternResult | None:
    detected = detect_scaled_pixel_grid(rgb, alpha)
    if detected is None:
        return None

    background = _resolve_clean_background(detected.rgb, detected.alpha)
    if background is None:
        return None
    background_rgb, foreground = background
    subject = _subject_components(foreground)
    if subject is None:
        return None
    ys, xs = np.nonzero(subject)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    if not 8 <= (x1 - x0) <= 160 or not 8 <= (y1 - y0) <= 160:
        return None
    cropped_rgb = detected.rgb[y0:y1, x0:x1]
    cropped_alpha = detected.alpha[y0:y1, x0:x1]

    # Opaque pixel-art sources use a deliberately clean, solid background.
    # Preserve every cell inside the tight subject rectangle just as a physical
    # bead chart does. Transparent inputs retain their explicit external cells.
    if np.any(alpha < 250):
        active = cropped_alpha >= 128
    else:
        active = np.ones(cropped_alpha.shape, dtype=bool)
    if not np.any(active):
        return None

    flattened = cropped_rgb[active]
    unique_rgb, inverse = np.unique(flattened, axis=0, return_inverse=True)
    unique_indices = np.asarray(palette.nearest_rgb_indices(unique_rgb), dtype=np.intp)
    index_grid = np.full(active.shape, -1, dtype=np.int32)
    index_grid[active] = unique_indices[inverse]
    logical = np.zeros((*active.shape, 4), dtype=np.uint8)
    logical[active, :3] = np.asarray(palette.rgb, dtype=np.uint8)[index_grid[active]]
    logical[active, 3] = 255
    height, width = active.shape
    code_grid = tuple(
        tuple(
            None if not active[y, x] else str(palette.codes[index_grid[y, x]])
            for x in range(width)
        )
        for y in range(height)
    )
    long_axis = max(width, height)
    cell_pixels = config.render_cell_pixels or max(8, min(24, 768 // long_axis))
    sprite_png, transparent_png, light_grid_png = render_products(logical, cell_pixels)
    metrics = {
        "schema_id": "BEAN_CPU_PATTERN_CONVERTER_V1",
        "route": "scaled_pixel_art_exact_v1",
        "cpu_only": True,
        "model_calls": 0,
        "gpu_calls": 0,
        "network_calls": 0,
        "input_dimensions_wh": [int(rgb.shape[1]), int(rgb.shape[0])],
        "detected_block_size": detected.block_size,
        "detected_logical_dimensions_wh": [int(detected.rgb.shape[1]), int(detected.rgb.shape[0])],
        "edge_coverage_xy": [round(detected.edge_coverage_x, 6), round(detected.edge_coverage_y, 6)],
        "exact_pixel_fraction": round(detected.exact_pixel_fraction, 6),
        "reconstruction_mae": round(detected.reconstruction_mae, 6),
        "background_rgb": [int(value) for value in background_rgb],
        "subject_bbox_logical_xyxy": [x0, y0, x1, y1],
        "background_policy": "keep_inside_subject_bbox" if not np.any(alpha < 250) else "preserve_alpha",
        "grid_dimensions_wh": [width, height],
        "long_axis": long_axis,
        "active_cells": int(np.count_nonzero(active)),
        "palette_color_count": int(len(set(int(value) for value in index_grid[active]))),
        "render_cell_pixels": cell_pixels,
    }
    return PatternResult(
        logical_rgba=logical,
        code_grid=code_grid,
        grid_width=width,
        grid_height=height,
        long_axis=long_axis,
        sprite_png=sprite_png,
        transparent_png=transparent_png,
        light_grid_png=light_grid_png,
        metrics=metrics,
    )


def _edge_background(rgb: np.ndarray) -> np.ndarray:
    edge = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]), axis=0)
    return np.median(edge, axis=0).astype(np.uint8)


def _resolve_clean_background(
    rgb: np.ndarray,
    alpha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    assessment = assess_pattern_source_arrays(rgb, alpha)
    if not assessment.passed or assessment.background_rgb is None or assessment.foreground is None:
        return None
    return assessment.background_rgb, assessment.foreground


def _subject_components(foreground: np.ndarray) -> np.ndarray | None:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.asarray(foreground, dtype=np.uint8),
        connectivity=8,
    )
    if count <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_id = int(np.argmax(areas)) + 1
    largest_area = int(stats[largest_id, cv2.CC_STAT_AREA])
    if largest_area < 4:
        return None
    lx = int(stats[largest_id, cv2.CC_STAT_LEFT])
    ly = int(stats[largest_id, cv2.CC_STAT_TOP])
    lw = int(stats[largest_id, cv2.CC_STAT_WIDTH])
    lh = int(stats[largest_id, cv2.CC_STAT_HEIGHT])
    margin = max(3, int(round(0.10 * max(lw, lh))))
    selected = labels == largest_id
    for component_id in range(1, count):
        if component_id == largest_id:
            continue
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        cx = int(stats[component_id, cv2.CC_STAT_LEFT])
        cy = int(stats[component_id, cv2.CC_STAT_TOP])
        cw = int(stats[component_id, cv2.CC_STAT_WIDTH])
        ch = int(stats[component_id, cv2.CC_STAT_HEIGHT])
        is_near_subject = (
            cx < lx + lw + margin
            and cx + cw > lx - margin
            and cy < ly + lh + margin
            and cy + ch > ly - margin
        )
        remote_bottom_artifact = (
            not is_near_subject
            and cy >= int(round(foreground.shape[0] * 0.88))
            and area < max(3, int(round(largest_area * 0.05)))
        )
        keep_by_area = area >= max(2, int(round(largest_area * 0.01)))
        if not remote_bottom_artifact and (keep_by_area or (area >= 2 and is_near_subject)):
            selected |= labels == component_id
    return selected


__all__ = ["ScaledPixelGrid", "detect_scaled_pixel_grid", "try_convert_scaled_pixel_art"]
