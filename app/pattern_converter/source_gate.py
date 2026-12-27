from __future__ import annotations

from dataclasses import dataclass
import io
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageOps


SourceGatePolicy = Literal["strict_v1", "cleanflat_direct_v1"]
STRICT_SOURCE_GATE_POLICY: SourceGatePolicy = "strict_v1"
CLEANFLAT_DIRECT_SOURCE_GATE_POLICY: SourceGatePolicy = "cleanflat_direct_v1"

_LIGHT_CHANNEL_MINIMUM = 235
_UNIFORM_DISTANCE = 8
_FLOOD_BACKGROUND_DISTANCE = 18
_MINIMUM_UNIFORM_EDGE_SHARE = 0.90
_MINIMUM_CONTACT_EDGE_SHARE = 0.75
_MINIMUM_BACKGROUND_SHARE = 0.15
_MAXIMUM_FOREGROUND_SHARE = 0.85
_MINIMUM_ANOMALY_MAIN_COMPONENT_SHARE = 0.90


@dataclass(frozen=True)
class BackgroundAssessment:
    passed: bool
    kind: str | None
    failure_code: str | None
    background_rgb: np.ndarray | None
    foreground: np.ndarray | None
    metrics: dict[str, Any]

    def failure_message(self) -> str:
        code = self.failure_code or "PATTERN_SOURCE_BACKGROUND_REJECTED"
        return f"{code}: clean transparent or uniform-light background required"


def assess_pattern_source_bytes(
    image_bytes: bytes,
    *,
    policy: SourceGatePolicy = STRICT_SOURCE_GATE_POLICY,
) -> BackgroundAssessment:
    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            rgba = np.asarray(ImageOps.exif_transpose(opened).convert("RGBA"), dtype=np.uint8)
    except Exception as exc:
        return BackgroundAssessment(
            passed=False,
            kind=None,
            failure_code="PATTERN_SOURCE_NOT_DECODABLE",
            background_rgb=None,
            foreground=None,
            metrics={"decode_error": str(exc)[:240]},
        )
    return assess_pattern_source_arrays(rgba[..., :3], rgba[..., 3], policy=policy)


def assess_pattern_source_arrays(
    rgb: np.ndarray,
    alpha: np.ndarray,
    *,
    policy: SourceGatePolicy = STRICT_SOURCE_GATE_POLICY,
) -> BackgroundAssessment:
    source = np.asarray(rgb, dtype=np.uint8)
    opacity = np.asarray(alpha, dtype=np.uint8)
    if source.ndim != 3 or source.shape[2] != 3 or opacity.shape != source.shape[:2] or min(opacity.shape) < 1:
        return BackgroundAssessment(
            passed=False,
            kind=None,
            failure_code="PATTERN_SOURCE_ARRAY_SHAPE_INVALID",
            background_rgb=None,
            foreground=None,
            metrics={"rgb_shape": list(source.shape), "alpha_shape": list(opacity.shape)},
        )
    if policy not in {STRICT_SOURCE_GATE_POLICY, CLEANFLAT_DIRECT_SOURCE_GATE_POLICY}:
        raise ValueError(f"unsupported pattern source gate policy: {policy}")

    edge_alpha = np.concatenate((opacity[0], opacity[-1], opacity[:, 0], opacity[:, -1]), axis=0)
    edge_rgb = np.concatenate((source[0], source[-1], source[:, 0], source[:, -1]), axis=0)
    background_rgb = np.median(edge_rgb, axis=0).astype(np.uint8)

    if np.any(opacity < 250):
        transparent_edge_share = float(np.mean(edge_alpha < 16))
        foreground = opacity >= 128
        metrics = {
            "transparent_edge_share": round(transparent_edge_share, 8),
            "minimum_transparent_edge_share": 0.90,
            "foreground_pixels": int(np.count_nonzero(foreground)),
            "transparent_pixels": int(np.count_nonzero(opacity < 16)),
        }
        if transparent_edge_share < 0.90:
            return BackgroundAssessment(False, "transparent", "PATTERN_SOURCE_ALPHA_EDGE_NOT_TRANSPARENT", background_rgb, None, metrics)
        if not np.any(foreground):
            return BackgroundAssessment(False, "transparent", "PATTERN_SOURCE_ALPHA_EMPTY_FOREGROUND", background_rgb, None, metrics)
        if not np.any(opacity < 16):
            return BackgroundAssessment(False, "transparent", "PATTERN_SOURCE_ALPHA_EMPTY_BACKGROUND", background_rgb, None, metrics)
        return BackgroundAssessment(True, "transparent", None, background_rgb, foreground, metrics)

    if policy == CLEANFLAT_DIRECT_SOURCE_GATE_POLICY:
        return _assess_cleanflat_opaque(source)

    edge_distance = np.max(np.abs(edge_rgb.astype(np.int16) - background_rgb.astype(np.int16)), axis=1)
    uniform_edge_share = float(np.mean(edge_distance <= 8))
    foreground = np.max(np.abs(source.astype(np.int16) - background_rgb.astype(np.int16)), axis=2) >= 16
    metrics = {
        "background_rgb": [int(value) for value in background_rgb],
        "background_min_channel": int(background_rgb.min()),
        "minimum_background_channel": 235,
        "uniform_edge_share": round(uniform_edge_share, 8),
        "minimum_uniform_edge_share": 0.90,
        "edge_max_channel_distance": 8,
        "foreground_pixels": int(np.count_nonzero(foreground)),
    }
    if int(background_rgb.min()) < 235:
        return BackgroundAssessment(False, "uniform_light_opaque", "PATTERN_SOURCE_OPAQUE_BACKGROUND_TOO_DARK", background_rgb, None, metrics)
    if uniform_edge_share < 0.90:
        return BackgroundAssessment(False, "uniform_light_opaque", "PATTERN_SOURCE_OPAQUE_EDGE_NOT_UNIFORM", background_rgb, None, metrics)
    return BackgroundAssessment(True, "uniform_light_opaque", None, background_rgb, foreground, metrics)


def _corner_blocks(source: np.ndarray) -> tuple[int, dict[str, np.ndarray]]:
    height, width = source.shape[:2]
    size = min(height, width, max(4, min(height, width) // 32))
    return size, {
        "top_left": source[:size, :size],
        "top_right": source[:size, width - size :],
        "bottom_left": source[height - size :, :size],
        "bottom_right": source[height - size :, width - size :],
    }


def _edge_rows(source: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "top": source[0],
        "bottom": source[-1],
        "left": source[:, 0],
        "right": source[:, -1],
    }


def _boundary_seed_mask(valid: np.ndarray) -> np.ndarray:
    seeds = np.zeros_like(valid, dtype=bool)
    seeds[0, :] = valid[0, :]
    seeds[-1, :] = valid[-1, :]
    seeds[:, 0] |= valid[:, 0]
    seeds[:, -1] |= valid[:, -1]
    return seeds


def _flood_opaque_foreground(
    source: np.ndarray,
    background_rgb: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    distance = np.max(
        np.abs(source.astype(np.int16) - background_rgb.astype(np.int16)),
        axis=2,
    )
    near_background = distance <= _FLOOD_BACKGROUND_DISTANCE
    closed_barrier = cv2.morphologyEx(
        (~near_background).astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8),
    ).astype(bool)
    traversable = ~closed_barrier
    boundary_seeds = _boundary_seed_mask(near_background & traversable)
    component_count, labels = cv2.connectedComponents(
        traversable.astype(np.uint8),
        connectivity=8,
    )
    seed_labels = np.unique(labels[boundary_seeds])
    seed_labels = seed_labels[seed_labels != 0]
    flooded_background = (
        np.isin(labels, seed_labels)
        if seed_labels.size
        else np.zeros_like(traversable, dtype=bool)
    )
    foreground = ~flooded_background
    return foreground, {
        "background_distance_threshold": _FLOOD_BACKGROUND_DISTANCE,
        "near_background_pixels": int(np.count_nonzero(near_background)),
        "closed_barrier_pixels": int(np.count_nonzero(closed_barrier)),
        "traversable_component_count": int(component_count - 1),
        "boundary_seed_pixels": int(np.count_nonzero(boundary_seeds)),
        "flooded_background_pixels": int(np.count_nonzero(flooded_background)),
    }


def _main_component_metrics(foreground: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        foreground.astype(np.uint8),
        connectivity=8,
    )
    if count <= 1:
        return np.zeros_like(foreground, dtype=bool), {
            "component_count": 0,
            "main_component_pixels": 0,
            "main_component_bbox_xywh": None,
            "main_component_bbox_fill_share": None,
            "main_component_touches": [],
            "main_component_crosses_central_region": False,
            "main_component_is_edge_band": False,
        }

    main_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    main = labels == main_id
    x = int(stats[main_id, cv2.CC_STAT_LEFT])
    y = int(stats[main_id, cv2.CC_STAT_TOP])
    width = int(stats[main_id, cv2.CC_STAT_WIDTH])
    height = int(stats[main_id, cv2.CC_STAT_HEIGHT])
    pixels = int(stats[main_id, cv2.CC_STAT_AREA])
    bbox_fill_share = float(pixels / (width * height))
    image_height, image_width = foreground.shape
    central = main[
        image_height // 4 : image_height - image_height // 4,
        image_width // 4 : image_width - image_width // 4,
    ]
    touches = [
        name
        for name, condition in (
            ("top", y == 0),
            ("bottom", y + height == image_height),
            ("left", x == 0),
            ("right", x + width == image_width),
        )
        if condition
    ]
    horizontal_edge_band = bool(
        ("top" in touches or "bottom" in touches)
        and width >= 0.75 * image_width
        and (
            height <= 0.20 * image_height
            or bbox_fill_share >= 0.80
        )
    )
    vertical_edge_band = bool(
        ("left" in touches or "right" in touches)
        and height >= 0.75 * image_height
        and (
            width <= 0.20 * image_width
            or bbox_fill_share >= 0.80
        )
    )
    return main, {
        "component_count": int(count - 1),
        "main_component_pixels": pixels,
        "main_component_bbox_xywh": [x, y, width, height],
        "main_component_bbox_fill_share": round(bbox_fill_share, 8),
        "main_component_touches": touches,
        "main_component_crosses_central_region": bool(np.any(central)),
        "main_component_is_edge_band": horizontal_edge_band or vertical_edge_band,
    }


def _assess_cleanflat_opaque(source: np.ndarray) -> BackgroundAssessment:
    corner_size, corners = _corner_blocks(source)
    corner_pixels = np.concatenate(
        [corner.reshape(-1, 3) for corner in corners.values()],
        axis=0,
    )
    background_rgb = np.median(corner_pixels, axis=0).astype(np.uint8)
    corner_metrics: dict[str, dict[str, Any]] = {}
    all_corners_clean = True
    for name, corner in corners.items():
        pixels = corner.reshape(-1, 3)
        distance = np.max(
            np.abs(pixels.astype(np.int16) - background_rgb.astype(np.int16)),
            axis=1,
        )
        light_share = float(np.mean(np.min(pixels, axis=1) >= _LIGHT_CHANNEL_MINIMUM))
        uniform_share = float(np.mean(distance <= _UNIFORM_DISTANCE))
        median_rgb = np.median(pixels, axis=0).astype(np.uint8)
        median_distance = int(
            np.max(
                np.abs(median_rgb.astype(np.int16) - background_rgb.astype(np.int16))
            )
        )
        clean = bool(
            light_share >= _MINIMUM_UNIFORM_EDGE_SHARE
            and uniform_share >= _MINIMUM_UNIFORM_EDGE_SHARE
            and int(median_rgb.min()) >= _LIGHT_CHANNEL_MINIMUM
            and median_distance <= _UNIFORM_DISTANCE
        )
        all_corners_clean = all_corners_clean and clean
        corner_metrics[name] = {
            "median_rgb": [int(value) for value in median_rgb],
            "median_background_distance": median_distance,
            "light_share": round(light_share, 8),
            "uniform_share": round(uniform_share, 8),
            "clean": clean,
        }

    sides = _edge_rows(source)
    side_uniform_share: dict[str, float] = {}
    edge_parts: list[np.ndarray] = []
    for name, side in sides.items():
        distance = np.max(
            np.abs(side.astype(np.int16) - background_rgb.astype(np.int16)),
            axis=1,
        )
        edge_parts.append(distance)
        side_uniform_share[name] = float(np.mean(distance <= _UNIFORM_DISTANCE))
    edge_distance = np.concatenate(edge_parts, axis=0)
    uniform_edge_share = float(np.mean(edge_distance <= _UNIFORM_DISTANCE))
    clean_side_count = sum(
        share >= _MINIMUM_UNIFORM_EDGE_SHARE
        for share in side_uniform_share.values()
    )
    strict_uniform_edges = uniform_edge_share >= _MINIMUM_UNIFORM_EDGE_SHARE

    foreground, flood_metrics = _flood_opaque_foreground(source, background_rgb)
    background_share = float(np.mean(~foreground))
    foreground_share = float(np.mean(foreground))
    main_component, component_metrics = _main_component_metrics(foreground)

    height, width = foreground.shape
    boundary = np.zeros_like(foreground, dtype=bool)
    boundary[0, :] = True
    boundary[-1, :] = True
    boundary[:, 0] = True
    boundary[:, -1] = True
    full_distance = np.max(
        np.abs(source.astype(np.int16) - background_rgb.astype(np.int16)),
        axis=2,
    )
    edge_anomaly = boundary & (full_distance > _UNIFORM_DISTANCE)
    edge_anomaly_pixels = int(np.count_nonzero(edge_anomaly))
    anomaly_main_pixels = int(np.count_nonzero(edge_anomaly & main_component))
    anomaly_main_share = (
        float(anomaly_main_pixels / edge_anomaly_pixels)
        if edge_anomaly_pixels
        else 1.0
    )
    light = np.min(source, axis=2) >= _LIGHT_CHANNEL_MINIMUM
    near_background_noise = (
        edge_anomaly
        & light
        & (full_distance <= _FLOOD_BACKGROUND_DISTANCE)
    )
    structural_edge_anomaly = edge_anomaly & ~near_background_noise
    structural_anomaly_pixels = int(np.count_nonzero(structural_edge_anomaly))
    structural_anomaly_main_pixels = int(
        np.count_nonzero(structural_edge_anomaly & main_component)
    )
    structural_anomaly_main_share = (
        float(structural_anomaly_main_pixels / structural_anomaly_pixels)
        if structural_anomaly_pixels
        else 1.0
    )

    foreground_nonempty = bool(np.any(foreground))
    background_area_valid = background_share >= _MINIMUM_BACKGROUND_SHARE
    foreground_area_valid = foreground_share <= _MAXIMUM_FOREGROUND_SHARE
    central_subject = bool(component_metrics["main_component_crosses_central_region"])
    edge_band_artifact = bool(component_metrics["main_component_is_edge_band"])
    edge_anomalies_explained = (
        structural_anomaly_main_share
        >= _MINIMUM_ANOMALY_MAIN_COMPONENT_SHARE
    )
    strict_edge_path = bool(strict_uniform_edges and edge_anomalies_explained)
    single_edge_contact = bool(
        not strict_uniform_edges
        and uniform_edge_share >= _MINIMUM_CONTACT_EDGE_SHARE
        and clean_side_count >= 3
        and sum(
            share < _MINIMUM_UNIFORM_EDGE_SHARE
            for share in side_uniform_share.values()
        )
        <= 1
        and structural_anomaly_pixels > 0
        and edge_anomalies_explained
        and central_subject
        and not edge_band_artifact
    )
    accepted_edge_path = strict_edge_path or single_edge_contact
    decision_path = (
        "strict_uniform_edges"
        if strict_edge_path
        else "single_edge_subject_contact"
        if single_edge_contact
        else "rejected"
    )

    metrics: dict[str, Any] = {
        "policy": CLEANFLAT_DIRECT_SOURCE_GATE_POLICY,
        "decision_path": decision_path,
        "background_rgb": [int(value) for value in background_rgb],
        "background_min_channel": int(background_rgb.min()),
        "minimum_background_channel": _LIGHT_CHANNEL_MINIMUM,
        "uniform_edge_share": round(uniform_edge_share, 8),
        "minimum_uniform_edge_share": _MINIMUM_UNIFORM_EDGE_SHARE,
        "minimum_contact_edge_share": _MINIMUM_CONTACT_EDGE_SHARE,
        "edge_max_channel_distance": _UNIFORM_DISTANCE,
        "side_uniform_share": {
            name: round(share, 8) for name, share in side_uniform_share.items()
        },
        "clean_side_count": int(clean_side_count),
        "corner_block_size": int(corner_size),
        "all_corners_clean": bool(all_corners_clean),
        "corners": corner_metrics,
        **flood_metrics,
        "background_pixels": int(np.count_nonzero(~foreground)),
        "background_share": round(background_share, 8),
        "minimum_background_share": _MINIMUM_BACKGROUND_SHARE,
        "foreground_pixels": int(np.count_nonzero(foreground)),
        "foreground_share": round(foreground_share, 8),
        "maximum_foreground_share": _MAXIMUM_FOREGROUND_SHARE,
        **component_metrics,
        "edge_anomaly_pixels": edge_anomaly_pixels,
        "edge_anomaly_main_component_pixels": anomaly_main_pixels,
        "edge_anomaly_main_component_share": round(anomaly_main_share, 8),
        "minimum_edge_anomaly_main_component_share": _MINIMUM_ANOMALY_MAIN_COMPONENT_SHARE,
        "edge_near_background_noise_pixels": int(
            np.count_nonzero(near_background_noise)
        ),
        "edge_structural_anomaly_pixels": structural_anomaly_pixels,
        "edge_structural_anomaly_main_component_pixels": structural_anomaly_main_pixels,
        "edge_structural_anomaly_main_component_share": round(
            structural_anomaly_main_share,
            8,
        ),
        "gates": {
            "background_is_light": int(background_rgb.min()) >= _LIGHT_CHANNEL_MINIMUM,
            "all_corners_clean": bool(all_corners_clean),
            "accepted_edge_path": bool(accepted_edge_path),
            "edge_anomalies_explained_by_main_component": bool(
                edge_anomalies_explained
            ),
            "background_area_valid": bool(background_area_valid),
            "foreground_nonempty": bool(foreground_nonempty),
            "foreground_area_valid": bool(foreground_area_valid),
            "main_component_crosses_central_region": bool(central_subject),
            "main_component_is_not_edge_band": not edge_band_artifact,
        },
    }

    if int(background_rgb.min()) < _LIGHT_CHANNEL_MINIMUM:
        return BackgroundAssessment(False, "uniform_light_opaque", "PATTERN_SOURCE_OPAQUE_BACKGROUND_TOO_DARK", background_rgb, None, metrics)
    if not all_corners_clean or not accepted_edge_path:
        return BackgroundAssessment(False, "uniform_light_opaque", "PATTERN_SOURCE_OPAQUE_EDGE_NOT_UNIFORM", background_rgb, None, metrics)
    if not foreground_nonempty:
        return BackgroundAssessment(False, "uniform_light_opaque", "PATTERN_SOURCE_OPAQUE_EMPTY_FOREGROUND", background_rgb, None, metrics)
    if not background_area_valid or not foreground_area_valid or not central_subject or edge_band_artifact:
        return BackgroundAssessment(False, "uniform_light_opaque", "PATTERN_SOURCE_OPAQUE_FOREGROUND_INVALID", background_rgb, None, metrics)
    return BackgroundAssessment(True, "uniform_light_opaque", None, background_rgb, foreground, metrics)


__all__ = [
    "BackgroundAssessment",
    "CLEANFLAT_DIRECT_SOURCE_GATE_POLICY",
    "STRICT_SOURCE_GATE_POLICY",
    "SourceGatePolicy",
    "assess_pattern_source_arrays",
    "assess_pattern_source_bytes",
]
