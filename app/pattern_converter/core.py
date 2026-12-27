from __future__ import annotations

from collections import defaultdict, deque
import io
import math
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.pattern_converter.color import delta_e00, rgb_to_lab, rgb_to_oklab
from app.pattern_converter.models import ConverterConfig, PatternConversionError, PatternResult
from app.pattern_converter.pixel_grid import _subject_components, try_convert_scaled_pixel_art
from app.pattern_converter.render import render_products


_CROSS = np.asarray([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
_FULL = np.ones((3, 3), dtype=np.uint8)


def _disk(radius: int) -> np.ndarray:
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return ((xx * xx + yy * yy) <= radius * radius).astype(np.uint8)


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise PatternConversionError("foreground mask is empty")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(np.asarray(mask, dtype=np.uint8), 1, constant_values=0)
    inverse = (1 - padded).astype(np.uint8)
    flooded = inverse.copy()
    cv2.floodFill(flooded, None, (0, 0), 2)
    holes = flooded == 1
    return (padded.astype(bool) | holes)[1:-1, 1:-1]


def _largest_component(mask: np.ndarray, *, connectivity: int = 8) -> np.ndarray:
    count, labels = cv2.connectedComponents(np.asarray(mask, dtype=np.uint8), connectivity=connectivity)
    if count <= 1:
        raise PatternConversionError("foreground mask has no component")
    areas = np.bincount(labels.ravel(), minlength=count)
    areas[0] = 0
    return labels == int(np.argmax(areas))


def _decode_image(image_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGBA")
            rgba = np.asarray(image, dtype=np.uint8)
    except Exception as exc:
        raise PatternConversionError(f"unable to read PNG/image bytes: {exc}") from exc
    return rgba[..., :3].copy(), rgba[..., 3].copy()


def _decode_mask(mask_bytes: bytes, shape: tuple[int, int]) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(mask_bytes)) as opened:
            mask = np.asarray(ImageOps.exif_transpose(opened).convert("L"), dtype=np.uint8)
    except Exception as exc:
        raise PatternConversionError(f"unable to read mask bytes: {exc}") from exc
    if mask.shape != shape:
        raise PatternConversionError("mask dimensions do not match image")
    return mask >= 128


def _centered_grabcut(rgb: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    height, width = rgb.shape[:2]
    if min(height, width) < 32:
        raise PatternConversionError("image is too small for background inference")
    mask = np.full((height, width), cv2.GC_PR_BGD, dtype=np.uint8)
    border = max(2, int(round(min(width, height) * 0.025)))
    mask[:border] = cv2.GC_BGD
    mask[-border:] = cv2.GC_BGD
    mask[:, :border] = cv2.GC_BGD
    mask[:, -border:] = cv2.GC_BGD
    yy, xx = np.indices((height, width), dtype=np.float64)
    ellipse = ((xx - 0.50 * width) / (0.46 * width)) ** 2 + ((yy - 0.51 * height) / (0.46 * height)) ** 2 <= 1.0
    mask[ellipse & (mask != cv2.GC_BGD)] = cv2.GC_PR_FGD
    x0, x1 = int(round(0.34 * width)), int(round(0.66 * width))
    y0, y1 = int(round(0.32 * height)), int(round(0.70 * height))
    mask[y0:y1, x0:x1] = cv2.GC_FGD
    background_model = np.zeros((1, 65), dtype=np.float64)
    foreground_model = np.zeros((1, 65), dtype=np.float64)
    # GrabCut initializes its GMMs from OpenCV's process-global RNG.  Reset it
    # for every opaque input so identical bytes cannot produce different masks.
    cv2.setRNGSeed(0)
    cv2.grabCut(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        mask,
        None,
        background_model,
        foreground_model,
        5,
        cv2.GC_INIT_WITH_MASK,
    )
    foreground = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    count, labels = cv2.connectedComponents(foreground.astype(np.uint8), connectivity=8)
    core_ids = {int(value) for value in np.unique(labels[y0:y1, x0:x1]) if int(value)}
    if not core_ids:
        raise PatternConversionError("background inference found no subject touching the identity core")
    kept = np.isin(labels, tuple(sorted(core_ids)))
    kept = cv2.morphologyEx(kept.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    kept = _fill_holes(kept)
    if not np.any(kept):
        raise PatternConversionError("background inference removed the whole subject")
    return kept, {
        "source": "fixed_centered_grabcut_v1",
        "iterations": 5,
        "opencv_rng_seed": 0,
        "border_pixels": border,
        "raw_components": int(count - 1),
        "core_component_ids": sorted(core_ids),
    }


def _resolve_mask(
    rgb: np.ndarray,
    alpha: np.ndarray,
    mask_bytes: bytes | None,
    config: ConverterConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    if mask_bytes is not None:
        return _decode_mask(mask_bytes, alpha.shape), {"source": "explicit_mask"}
    if np.any(alpha < 250):
        return alpha >= 16, {"source": "embedded_alpha"}
    if not config.infer_background:
        raise PatternConversionError("opaque input needs an explicit mask when infer_background is disabled")
    return _centered_grabcut(rgb)


def _clean_mask(mask: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    original = np.asarray(mask, dtype=bool)
    x0, y0, x1, y1 = _bbox(original)
    short_side = min(x1 - x0, y1 - y0)
    opening_radius = max(1, int(round(short_side / 96.0)))
    closing_radius = max(1, opening_radius // 2)
    opened = cv2.morphologyEx(original.astype(np.uint8), cv2.MORPH_OPEN, _disk(opening_radius)).astype(bool)
    if not np.any(opened):
        opened = original
    closed = cv2.morphologyEx(opened.astype(np.uint8), cv2.MORPH_CLOSE, _disk(closing_radius)).astype(bool)
    cleaned = _largest_component(_fill_holes(closed))
    return cleaned, {
        "opening_radius_pixels": opening_radius,
        "closing_radius_pixels": closing_radius,
        "foreground_pixels_before": int(np.count_nonzero(original)),
        "foreground_pixels_after": int(np.count_nonzero(cleaned)),
    }


def _clean_mask_significant_union(mask: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    original = np.asarray(mask, dtype=bool)
    x0, y0, x1, y1 = _bbox(original)
    short_side = min(x1 - x0, y1 - y0)
    opening_radius = max(1, int(round(short_side / 96.0)))
    closing_radius = max(1, opening_radius // 2)
    opened = cv2.morphologyEx(original.astype(np.uint8), cv2.MORPH_OPEN, _disk(opening_radius)).astype(bool)
    if not np.any(opened):
        opened = original
    closed = cv2.morphologyEx(opened.astype(np.uint8), cv2.MORPH_CLOSE, _disk(closing_radius)).astype(bool)
    filled = _fill_holes(closed)
    selected = _subject_components(filled)
    if selected is None or not np.any(selected):
        raise PatternConversionError("foreground mask has no significant subject component")
    selected = np.asarray(selected, dtype=bool)
    return selected, {
        "algorithm": "morphology_fill_then_significant_component_union_v1",
        "opening_radius_pixels": opening_radius,
        "closing_radius_pixels": closing_radius,
        "foreground_pixels_before": int(np.count_nonzero(original)),
        "foreground_pixels_after_morphology_and_fill": int(np.count_nonzero(filled)),
        "foreground_pixels_after": int(np.count_nonzero(selected)),
        "components_after_fill": int(cv2.connectedComponents(filled.astype(np.uint8), connectivity=8)[0] - 1),
        "components_after_union": int(cv2.connectedComponents(selected.astype(np.uint8), connectivity=8)[0] - 1),
    }


def _masked_gaussian(rgb: np.ndarray, support: np.ndarray, sigma: float) -> np.ndarray:
    weight = support.astype(np.float32)
    denominator = cv2.GaussianBlur(weight, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    output = np.full(rgb.shape, 255.0, dtype=np.float32)
    for channel in range(3):
        numerator = cv2.GaussianBlur(
            rgb[..., channel].astype(np.float32) * weight,
            (0, 0),
            sigma,
            borderType=cv2.BORDER_CONSTANT,
        )
        output[..., channel] = numerator / np.maximum(denominator, 1e-6)
    output[~support] = 255.0
    return np.clip(output, 0.0, 255.0)


def _assign_labels(values: np.ndarray, centres: np.ndarray, *, chunk: int = 80_000) -> np.ndarray:
    output = np.empty(len(values), dtype=np.int16)
    for start in range(0, len(values), chunk):
        selected = values[start : start + chunk]
        distance = np.sum((selected[:, None, :] - centres[None, :, :]) ** 2, axis=2)
        output[start : start + len(selected)] = np.argmin(distance, axis=1).astype(np.int16)
    return output


def _deterministic_kmeans(points: np.ndarray, requested_k: int, max_points: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    values = np.asarray(points, dtype=np.float64)
    if not len(values):
        raise PatternConversionError("no foreground colors to quantize")
    if len(values) > max_points:
        indices = np.linspace(0, len(values) - 1, max_points, dtype=np.int64)
        training = values[indices]
    else:
        training = values
    unique = np.unique(np.round(training, 5), axis=0)
    k = min(requested_k, len(unique))
    global_mean = np.mean(training, axis=0)
    first = int(np.argmin(np.sum((training - global_mean) ** 2, axis=1)))
    centres = [training[first].copy()]
    minimum = np.sum((training - centres[0]) ** 2, axis=1)
    for _ in range(1, k):
        chosen = int(np.argmax(minimum))
        centres.append(training[chosen].copy())
        minimum = np.minimum(minimum, np.sum((training - centres[-1]) ** 2, axis=1))
    centre_array = np.asarray(centres, dtype=np.float64)
    iterations = 0
    previous: np.ndarray | None = None
    for iteration in range(1, 19):
        labels = _assign_labels(training, centre_array)
        iterations = iteration
        if previous is not None and np.array_equal(labels, previous):
            break
        updated = centre_array.copy()
        for cluster in range(k):
            members = labels == cluster
            if np.any(members):
                updated[cluster] = np.mean(training[members], axis=0)
        previous = labels
        if np.max(np.abs(updated - centre_array)) <= 1e-8:
            centre_array = updated
            break
        centre_array = updated
    all_labels = _assign_labels(values, centre_array)
    return centre_array, all_labels, {
        "requested_regions": requested_k,
        "resolved_regions": k,
        "training_points": int(len(training)),
        "foreground_points": int(len(values)),
        "iterations": iterations,
        "deterministic": True,
    }


def _nearest_palette(palette: Any, labs: np.ndarray) -> np.ndarray:
    if hasattr(palette, "nearest_indices"):
        return np.asarray(palette.nearest_indices(np.asarray(labs, dtype=np.float64)), dtype=np.int32)
    distances = delta_e00(np.asarray(labs)[:, None, :], np.asarray(palette.lab)[None, :, :])
    return np.argmin(distances, axis=1).astype(np.int32)


def _unique_palette_assignment(centres: np.ndarray, palette: Any) -> tuple[np.ndarray, np.ndarray]:
    costs = delta_e00(centres[:, None, :], np.asarray(palette.lab)[None, :, :])
    order = np.lexsort((np.tile(np.arange(costs.shape[1]), costs.shape[0]), np.repeat(np.arange(costs.shape[0]), costs.shape[1]), costs.ravel()))
    assigned_rows: set[int] = set()
    assigned_columns: set[int] = set()
    selected = np.full(len(centres), -1, dtype=np.int32)
    for flat in order:
        row, column = divmod(int(flat), costs.shape[1])
        if row in assigned_rows or column in assigned_columns:
            continue
        selected[row] = column
        assigned_rows.add(row)
        assigned_columns.add(column)
        if len(assigned_rows) == len(centres):
            break
    if np.any(selected < 0):
        raise PatternConversionError("unable to assign region colors to palette")
    return selected, costs[np.arange(len(centres)), selected]


def _components_by_cluster(label_map: np.ndarray, support: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    components = np.full(label_map.shape, -1, dtype=np.int32)
    cluster_for: list[int] = []
    offset = 0
    for cluster in range(k):
        count, local = cv2.connectedComponents((support & (label_map == cluster)).astype(np.uint8), connectivity=4)
        if count > 1:
            selected = local > 0
            components[selected] = local[selected] - 1 + offset
            cluster_for.extend([cluster] * (count - 1))
            offset += count - 1
    areas = np.bincount(components[support], minlength=offset).astype(np.int64)
    return components, areas, np.asarray(cluster_for, dtype=np.int16)


def _merge_small_components(
    label_map: np.ndarray,
    support: np.ndarray,
    centres: np.ndarray,
    fraction: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    output = np.asarray(label_map, dtype=np.int16).copy()
    components, areas, cluster_for = _components_by_cluster(output, support, len(centres))
    adjacency: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for first, second, valid in (
        (components[:, :-1], components[:, 1:], support[:, :-1] & support[:, 1:]),
        (components[:-1, :], components[1:, :], support[:-1, :] & support[1:, :]),
    ):
        boundary = valid & (first != second)
        if not np.any(boundary):
            continue
        pairs, counts = np.unique(np.stack([first[boundary], second[boundary]], axis=1), axis=0, return_counts=True)
        for (left, right), count in zip(pairs.tolist(), counts.tolist()):
            adjacency[int(left)][int(right)] += int(count)
            adjacency[int(right)][int(left)] += int(count)
    threshold = int(math.ceil(np.count_nonzero(support) * fraction))
    merged = 0
    for component_id in sorted((int(i) for i, area in enumerate(areas) if int(area) < threshold), key=lambda i: (int(areas[i]), i)):
        neighbours = adjacency.get(component_id, {})
        if not neighbours:
            continue
        origin = int(cluster_for[component_id])
        ranked: list[tuple[int, float, int, int]] = []
        for neighbour_id, shared in neighbours.items():
            target = int(cluster_for[neighbour_id])
            distance = float(delta_e00(centres[origin][None, :], centres[target][None, :])[0])
            ranked.append((-shared, distance, neighbour_id, target))
        ranked.sort()
        output[components == component_id] = ranked[0][3]
        merged += 1
    return output, {"threshold_pixels": threshold, "components_before": int(len(areas)), "components_merged": merged}


def _detect_anchors(
    smoothed: np.ndarray,
    support: np.ndarray,
    sigma: float,
    palette: Any,
    fraction: float,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    context = _masked_gaussian(smoothed, support, max(3.0, sigma * 2.5))
    lab = rgb_to_lab(smoothed)
    salience = delta_e00(lab, rgb_to_lab(context))
    inner = cv2.erode(support.astype(np.uint8), _FULL, iterations=max(1, int(round(sigma)))).astype(bool)
    values = salience[inner]
    union = np.zeros_like(support, dtype=bool)
    palette_map = np.full(support.shape, -1, dtype=np.int32)
    if not len(values):
        return union, palette_map, []
    threshold = max(8.0, float(np.percentile(values, 92.0)))
    count, components = cv2.connectedComponents((inner & (salience >= threshold)).astype(np.uint8), connectivity=8)
    subject_area = int(np.count_nonzero(support))
    minimum = max(3, int(math.ceil(subject_area * 0.00002)))
    maximum = max(1, int(math.ceil(subject_area * fraction)) - 1)
    candidates: list[tuple[tuple[float, float, int, int], np.ndarray, int, float, float]] = []
    for component_id in range(1, count):
        component = components == component_id
        area = int(np.count_nonzero(component))
        if area < minimum or area > maximum:
            continue
        ys, xs = np.nonzero(component)
        mean = float(np.mean(salience[component]))
        peak = float(np.max(salience[component]))
        score = mean * math.sqrt(area)
        candidates.append(((-score, -peak, int(ys.min()), int(xs.min())), component, area, mean, peak))
    candidates.sort(key=lambda item: item[0])
    rows: list[dict[str, Any]] = []
    for ordinal, (_, component, area, mean, peak) in enumerate(candidates[:6], start=1):
        remaining = component & ~union
        if not np.any(remaining):
            continue
        index = int(_nearest_palette(palette, np.mean(lab[remaining], axis=0, keepdims=True))[0])
        union |= remaining
        palette_map[remaining] = index
        rows.append({"ordinal": ordinal, "area_pixels": area, "mean_delta_e00": round(mean, 6), "peak_delta_e00": round(peak, 6), "palette_code": str(palette.codes[index])})
    return union, palette_map, rows


def _flatten(
    rgb: np.ndarray,
    support: np.ndarray,
    palette: Any,
    config: ConverterConfig,
) -> tuple[np.ndarray, set[int], dict[str, Any]]:
    x0, y0, x1, y1 = _bbox(support)
    sigma = max(1.5, min(x1 - x0, y1 - y0) / 96.0)
    smoothed = _masked_gaussian(rgb, support, sigma)
    lab = rgb_to_lab(smoothed)
    centres, labels, kmeans_metrics = _deterministic_kmeans(lab[support], config.region_count, config.max_kmeans_points)
    label_map = np.full(support.shape, -1, dtype=np.int16)
    label_map[support] = labels
    mapped, mapping_error = _unique_palette_assignment(centres, palette)
    anchors, anchor_indices, anchor_rows = _detect_anchors(smoothed, support, sigma, palette, config.small_region_fraction)
    merged, merge_metrics = _merge_small_components(label_map, support, centres, config.small_region_fraction)
    index_map = np.full(support.shape, -1, dtype=np.int32)
    index_map[support] = mapped[merged[support]]
    index_map[anchors] = anchor_indices[anchors]
    flat = np.zeros((*support.shape, 4), dtype=np.uint8)
    flat[..., :3] = 255
    flat[support, :3] = np.asarray(palette.rgb, dtype=np.uint8)[index_map[support]]
    flat[support, 3] = 255
    used = {int(value) for value in np.unique(index_map[support]).tolist()}
    return flat, used, {
        "sigma": round(float(sigma), 6),
        "kmeans": kmeans_metrics,
        "region_palette_codes": [str(palette.codes[int(value)]) for value in mapped],
        "region_palette_delta_e00": [round(float(value), 6) for value in mapping_error],
        "anchors": anchor_rows,
        "small_regions": merge_metrics,
        "flat_palette_color_count": len(used),
    }


def _resize_long(rgb: np.ndarray, mask: np.ndarray, long_axis: int) -> tuple[np.ndarray, np.ndarray]:
    height, width = mask.shape
    scale = long_axis / max(width, height)
    target = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return cv2.resize(rgb, target, interpolation=cv2.INTER_LANCZOS4), cv2.resize(mask.astype(np.uint8), target, interpolation=cv2.INTER_NEAREST).astype(bool)


def _boundary_four(active: np.ndarray) -> np.ndarray:
    padded = np.pad(active, 1, constant_values=False)
    interior = active & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return active & ~interior


def _choose_long_axis(flat_rgb: np.ndarray, support: np.ndarray, ladder: tuple[int, ...]) -> tuple[int, dict[str, Any]]:
    x0, y0, x1, y1 = _bbox(support)
    bbox_long_fraction = max((x1 - x0) / support.shape[1], (y1 - y0) / support.shape[0])
    resized_rgb, resized_mask = _resize_long(flat_rgb, support, 256)
    luma = resized_rgb.astype(np.float64) / 255.0 @ np.asarray([0.2126, 0.7152, 0.0722])
    gy, gx = np.gradient(luma)
    gradient = np.hypot(gx, gy)
    edge_mean = float(np.mean(gradient[resized_mask]))
    key_dark = resized_mask & (luma <= 0.38) & (gradient >= 0.04)
    key_dark_fraction = float(np.count_nonzero(key_dark) / max(1, np.count_nonzero(resized_mask)))
    _, shape = _resize_long(flat_rgb, support, 128)
    boundary = _boundary_four(shape)
    perimeter_ratio = float(np.count_nonzero(boundary) / math.sqrt(max(1, np.count_nonzero(shape))))
    components = {
        "occupancy_need": float(np.clip((0.86 - bbox_long_fraction) / 0.30, 0.0, 1.0)),
        "edge_complexity": float(np.clip(edge_mean / 0.08, 0.0, 1.0)),
        "key_dark_structure": float(np.clip(key_dark_fraction / 0.14, 0.0, 1.0)),
        "shape_complexity": float(np.clip((perimeter_ratio - 3.2) / 5.0, 0.0, 1.0)),
    }
    score = 0.30 * components["occupancy_need"] + 0.30 * components["edge_complexity"] + 0.20 * components["key_dark_structure"] + 0.20 * components["shape_complexity"]
    required = ladder[0] + (ladder[-1] - ladder[0]) * score
    selected = next((value for value in ladder if value >= required - 1e-12), ladder[-1])
    return selected, {"score": round(score, 6), "required_long_axis": round(required, 6), "components": {key: round(value, 6) for key, value in components.items()}, "ladder": list(ladder)}


def _nearest_even_ratio(long_axis: int, short_source: int, long_source: int) -> int:
    even_units = (long_axis * short_source + long_source) // (2 * long_source)
    return 2 * even_units


def _derive_axes(mask: np.ndarray, long_axis: int, minimum_short_axis: int) -> tuple[int, int]:
    x0, y0, x1, y1 = _bbox(mask)
    width, height = x1 - x0, y1 - y0
    if width >= height:
        return long_axis, min(long_axis, max(minimum_short_axis, _nearest_even_ratio(long_axis, height, width)))
    return min(long_axis, max(minimum_short_axis, _nearest_even_ratio(long_axis, width, height))), long_axis


def _resize_premultiplied(rgba: np.ndarray, width: int, height: int) -> np.ndarray:
    alpha = rgba[..., 3]
    premultiplied = rgba[..., :3] * alpha[..., None]
    target_alpha = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_LANCZOS4)
    target_premultiplied = cv2.resize(premultiplied, (width, height), interpolation=cv2.INTER_LANCZOS4)
    output = np.zeros((height, width, 4), dtype=np.float64)
    output[..., 3] = np.clip(target_alpha, 0.0, 1.0)
    output[..., :3] = target_premultiplied / np.maximum(output[..., 3, None], 1e-8)
    output[..., :3] = np.clip(output[..., :3], 0.0, 1.0)
    return output


def _compose(rgba_u8: np.ndarray, grid_width: int, grid_height: int, long_axis: int) -> tuple[np.ndarray, dict[str, Any]]:
    rgba = np.asarray(rgba_u8, dtype=np.float64) / 255.0
    support = rgba[..., 3] > 0.05
    x0, y0, x1, y1 = _bbox(support)
    tight = rgba[y0:y1, x0:x1]
    compactness = float(np.mean(tight[..., 3] > 0.05))
    small_mask = cv2.resize((tight[..., 3] > 0.05).astype(np.uint8), (128, max(1, int(round(128 * tight.shape[0] / tight.shape[1])))), interpolation=cv2.INTER_NEAREST).astype(bool)
    complexity = float(np.clip((_boundary_four(small_mask).sum() / math.sqrt(max(1, small_mask.sum())) - 3.2) / 5.0, 0.0, 1.0))
    safe_margin_cells = max(0.5, 2.0 - 0.5 * ((long_axis - 32.0) / 16.0))
    grid_pressure = (48.0 - long_axis) / 16.0
    unclamped = 0.81 + 0.04 * grid_pressure + 0.035 * complexity + 0.015 * (1.0 - compactness)
    maximum = 1.0 - 2.0 * safe_margin_cells / long_axis
    target_fraction = float(np.clip(unclamped, 0.79, maximum))
    pitch = max(8, int(math.ceil(768 / long_axis)))
    canvas_width, canvas_height = grid_width * pitch, grid_height * pitch
    safe_pixels = safe_margin_cells * pitch
    nominal_scale = target_fraction * max(canvas_width, canvas_height) / max(tight.shape[:2])
    fit_width = max(1.0, canvas_width - 2.0 * safe_pixels) / tight.shape[1]
    fit_height = max(1.0, canvas_height - 2.0 * safe_pixels) / tight.shape[0]
    scale = min(nominal_scale, fit_width, fit_height)
    target_width = max(1, min(canvas_width, int(round(tight.shape[1] * scale))))
    target_height = max(1, min(canvas_height, int(round(tight.shape[0] * scale))))
    resized = _resize_premultiplied(tight, target_width, target_height)
    origin_x = int(round((canvas_width - target_width) / 2.0))
    aspect = target_height / max(1, target_width)
    bottom_bias = 0.65 * float(np.clip((aspect - 0.70) / 0.90, 0.0, 1.0))
    center_y = (canvas_height - target_height) / 2.0
    baseline_y = canvas_height - safe_pixels - target_height
    low_y = int(math.ceil(safe_pixels))
    high_y = int(math.floor(canvas_height - safe_pixels - target_height))
    origin_y = int(np.clip(round((1.0 - bottom_bias) * center_y + bottom_bias * baseline_y), low_y, high_y))
    canvas = np.zeros((canvas_height, canvas_width, 4), dtype=np.float64)
    canvas[origin_y : origin_y + target_height, origin_x : origin_x + target_width] = resized
    return canvas, {
        "subject_bbox_xyxy": [x0, y0, x1, y1],
        "grid_dimensions_wh": [grid_width, grid_height],
        "cell_pitch_pixels": pitch,
        "subject_span_fraction": round(target_fraction, 6),
        "origin_xy_pixels": [origin_x, origin_y],
        "subject_dimensions_wh": [target_width, target_height],
    }


def _compose_tight_half_cell(
    rgba_u8: np.ndarray,
    grid_width: int,
    grid_height: int,
    long_axis: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    rgba = np.asarray(rgba_u8, dtype=np.float64) / 255.0
    support = rgba[..., 3] > 0.05
    x0, y0, x1, y1 = _bbox(support)
    tight = rgba[y0:y1, x0:x1]
    pitch = max(8, int(math.ceil(768 / long_axis)))
    canvas_width, canvas_height = grid_width * pitch, grid_height * pitch
    safe_pixels = 0.5 * pitch
    scale = min(
        max(1.0, canvas_width - 2.0 * safe_pixels) / tight.shape[1],
        max(1.0, canvas_height - 2.0 * safe_pixels) / tight.shape[0],
    )
    target_width = max(1, min(canvas_width, int(math.floor(tight.shape[1] * scale + 1e-9))))
    target_height = max(1, min(canvas_height, int(math.floor(tight.shape[0] * scale + 1e-9))))
    resized = _resize_premultiplied(tight, target_width, target_height)
    origin_x = (canvas_width - target_width) // 2
    origin_y = (canvas_height - target_height) // 2
    canvas = np.zeros((canvas_height, canvas_width, 4), dtype=np.float64)
    canvas[origin_y : origin_y + target_height, origin_x : origin_x + target_width] = resized
    return canvas, {
        "rule": "tight_bbox_aspect_max_fit_centered_safe_0.5_cell_v1",
        "subject_bbox_xyxy": [x0, y0, x1, y1],
        "grid_dimensions_wh": [grid_width, grid_height],
        "cell_pitch_pixels": pitch,
        "safe_margin_cells": 0.5,
        "origin_xy_pixels": [origin_x, origin_y],
        "subject_dimensions_wh": [target_width, target_height],
        "actual_margins_pixels_ltrb": [
            origin_x,
            origin_y,
            canvas_width - origin_x - target_width,
            canvas_height - origin_y - target_height,
        ],
    }


def _area_project(composed: np.ndarray, grid_width: int, grid_height: int) -> tuple[np.ndarray, np.ndarray]:
    pitch_y, pitch_x = composed.shape[0] // grid_height, composed.shape[1] // grid_width
    alpha = composed[..., 3].reshape(grid_height, pitch_y, grid_width, pitch_x).mean(axis=(1, 3))
    premultiplied = (composed[..., :3] * composed[..., 3, None]).reshape(grid_height, pitch_y, grid_width, pitch_x, 3).mean(axis=(1, 3))
    mean = premultiplied / np.maximum(alpha[..., None], 1e-8)
    mean[alpha <= 1e-8] = 1.0
    return alpha, np.clip(mean * 255.0, 0.0, 255.0)


def _initial_active(coverage: np.ndarray, threshold: float) -> np.ndarray:
    active = coverage >= threshold
    if not np.any(active):
        raise PatternConversionError("subject disappeared during grid projection")
    active = _largest_component(active)
    holes = _fill_holes(active) & (coverage >= min(0.015, threshold))
    return active | holes


def _geodesic_depth(component: np.ndarray, contact: np.ndarray) -> int:
    distance = np.full(component.shape, -1, dtype=np.int16)
    queue: deque[tuple[int, int]] = deque()
    for y, x in np.argwhere(contact):
        distance[y, x] = 0
        queue.append((int(y), int(x)))
    while queue:
        y, x = queue.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < component.shape[0] and 0 <= nx < component.shape[1] and component[ny, nx] and distance[ny, nx] < 0:
                distance[ny, nx] = distance[y, x] + 1
                queue.append((ny, nx))
    values = distance[component]
    return int(np.max(values)) if len(values) else 0


def _prune_spurs(mask: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    subject_area = int(np.count_nonzero(mask))
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _disk(2)).astype(bool)
    if not np.any(opened):
        return mask, {"removed_components": 0, "removed_cells": 0, "fallback": "opening_removed_subject"}
    residue = mask & ~opened
    count, labels = cv2.connectedComponents(residue.astype(np.uint8), connectivity=8)
    core_neighbours = cv2.dilate(opened.astype(np.uint8), _CROSS).astype(bool) & ~opened
    maximum_area = int(math.ceil(0.012 * subject_area))
    deleted = np.zeros_like(mask, dtype=bool)
    removed_components = 0
    for component_id in range(1, count):
        component = labels == component_id
        area = int(np.count_nonzero(component))
        contact = component & core_neighbours
        contact_count = int(np.count_nonzero(contact))
        depth = _geodesic_depth(component, contact) if contact_count else 0
        maximum_edt = float(np.max(cv2.distanceTransform(component.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)))
        remove = 6 <= area <= maximum_area and 1 <= contact_count <= 4 and depth >= 2 and maximum_edt <= math.sqrt(2.0) + 1e-6
        if remove:
            deleted |= component
            removed_components += 1
    pruned = mask & ~deleted
    pruned = _largest_component(pruned)
    pruned |= _fill_holes(pruned) & mask
    return pruned, {"removed_components": removed_components, "removed_cells": int(np.count_nonzero(deleted)), "active_before": subject_area, "active_after": int(np.count_nonzero(pruned))}


def _masked_grid_blur(lab: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    weights = cv2.GaussianBlur(mask.astype(np.float64), (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    output = lab.copy()
    for channel in range(3):
        numerator = cv2.GaussianBlur(np.where(mask, lab[..., channel], 0.0), (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
        valid = weights > 1e-8
        output[..., channel][valid] = numerator[valid] / weights[valid]
    return output


def _cell_medoid(composed_source: np.ndarray, y: int, x: int, current_lab: np.ndarray, pitch: int) -> np.ndarray | None:
    patch = composed_source[y * pitch : (y + 1) * pitch, x * pitch : (x + 1) * pitch]
    pixels = np.clip(patch[..., :3] * 255.0, 0.0, 255.0)[patch[..., 3] > 0.05]
    if not len(pixels):
        return None
    labs = rgb_to_lab(pixels)
    contrast = delta_e00(labs, current_lab[None, :])
    keep = max(1, int(math.ceil(len(pixels) * 0.25)))
    order = np.argsort(-contrast, kind="stable")[:keep]
    candidates = pixels[order]
    candidate_labs = labs[order]
    if len(candidates) > 96:
        indices = np.linspace(0, len(candidates) - 1, 96, dtype=np.int64)
        candidates, candidate_labs = candidates[indices], candidate_labs[indices]
    costs = delta_e00(candidate_labs[:, None, :], candidate_labs[None, :, :]).sum(axis=1)
    return candidates[int(np.argmin(costs))]


def _cell_center(composed_source: np.ndarray, y: int, x: int, pitch: int) -> np.ndarray | None:
    offset = (pitch - 1) // 2
    pixel = composed_source[y * pitch + offset, x * pitch + offset]
    if float(pixel[3]) <= 0.05:
        return None
    return np.clip(pixel[:3] * 255.0, 0.0, 255.0)


def _restore_features(
    index_grid: np.ndarray,
    active: np.ndarray,
    palette: Any,
    source_mean: np.ndarray,
    composed_source: np.ndarray,
    pitch: int,
    mode: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    if mode == "off":
        return index_grid, {"mode": "off", "replaced_cells": 0}
    output = index_grid.copy()
    source_lab = rgb_to_lab(source_mean)
    current_lab = np.zeros_like(source_lab)
    current_lab[active] = np.asarray(palette.lab)[output[active]]
    context = _masked_grid_blur(source_lab, active, 1.5)
    salience = delta_e00(source_lab, context)
    loss = delta_e00(source_lab, current_lab)
    score = np.minimum(salience, loss)
    distance = cv2.distanceTransform(active.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    interior = active & (distance >= 2.0)
    values = score[interior]
    if not len(values):
        return output, {"mode": mode, "replaced_cells": 0, "fallback": "no_interior"}
    threshold = max(8.0, float(np.percentile(values, 92.0)))
    local_max = score >= cv2.dilate(score.astype(np.float64), np.ones((3, 3), np.uint8)) - 1e-12
    ranked = sorted(((-float(score[y, x]), int(y), int(x)) for y, x in np.argwhere(interior & local_max & (score >= threshold))))
    peaks: list[tuple[int, int]] = []
    for _, y, x in ranked:
        if any((y - py) ** 2 + (x - px) ** 2 < 9.0 for py, px in peaks):
            continue
        peaks.append((y, x))
        if len(peaks) == 8:
            break
    selected: list[tuple[int, int]] = []
    for y, x in peaks:
        selected.append((y, x))
        neighbours = sorted((-float(score[ny, nx]), ny, nx) for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)) if 0 <= ny < active.shape[0] and 0 <= nx < active.shape[1] and interior[ny, nx])
        if neighbours and -neighbours[0][0] >= 0.75 * float(score[y, x]):
            point = (int(neighbours[0][1]), int(neighbours[0][2]))
            if point not in selected:
                selected.append(point)
    replaced = 0
    replaced_xy: list[list[int]] = []
    center_alpha_fallbacks = 0
    center_palette_delta_skips = 0
    palette_lab = np.asarray(palette.lab)
    for y, x in selected:
        if mode == "center":
            representative = _cell_center(composed_source, y, x, pitch)
            if representative is None:
                center_alpha_fallbacks += 1
                continue
            target_index = int(_nearest_palette(palette, rgb_to_lab(representative[None, :]))[0])
            current_index = int(output[y, x])
            palette_delta = float(
                delta_e00(
                    palette_lab[current_index][None, :],
                    palette_lab[target_index][None, :],
                )[0]
            )
            if palette_delta < 3.0:
                center_palette_delta_skips += 1
                continue
            output[y, x] = target_index
            replaced += 1
            replaced_xy.append([int(x), int(y)])
            continue
        representative = source_mean[y, x]
        if mode == "medoid":
            medoid = _cell_medoid(composed_source, y, x, current_lab[y, x], pitch)
            if medoid is not None:
                representative = medoid
        target_index = int(_nearest_palette(palette, rgb_to_lab(representative[None, :]))[0])
        target_distance = float(delta_e00(source_lab[y, x][None, :], np.asarray(palette.lab)[target_index][None, :])[0])
        if float(loss[y, x]) >= 8.0 and float(loss[y, x]) - target_distance >= 3.0:
            output[y, x] = target_index
            replaced += 1
            replaced_xy.append([int(x), int(y)])
    metrics = {
        "mode": mode,
        "threshold_delta_e00": round(threshold, 6),
        "peak_count": len(peaks),
        "selected_cells": len(selected),
        "selected_xy": [[int(x), int(y)] for y, x in selected],
        "replaced_cells": replaced,
        "replaced_xy": replaced_xy,
    }
    if mode == "center":
        metrics.update(
            {
                "representative": "upper_left_of_central_2x2_for_even_pitch",
                "center_offset_xy_within_cell": [(pitch - 1) // 2, (pitch - 1) // 2],
                "center_alpha_threshold": 0.05,
                "center_alpha_fallback_cells": center_alpha_fallbacks,
                "minimum_current_to_candidate_palette_delta_e00": 3.0,
                "center_palette_delta_lt_3_skipped_cells": center_palette_delta_skips,
            }
        )
    return output, metrics


def _compact_active_palette(
    index_grid: np.ndarray,
    active: np.ndarray,
    palette: Any,
    *,
    budget: int,
    protected_indices: set[int],
) -> tuple[np.ndarray, dict[str, Any]]:
    values, cell_counts = np.unique(index_grid[active], return_counts=True)
    used = [int(value) for value in values.tolist()]
    counts = {int(value): int(count) for value, count in zip(values.tolist(), cell_counts.tolist(), strict=True)}
    protected = sorted(int(value) for value in protected_indices if int(value) in counts)
    if not used:
        raise PatternConversionError("active palette compaction received no colours")
    if len(protected) > budget:
        raise PatternConversionError("protected feature colours exceed active palette budget")
    if len(used) <= budget:
        return index_grid.copy(), {
            "branch": "passthrough",
            "budget": budget,
            "original_palette_color_count": len(used),
            "final_palette_color_count": len(used),
            "protected_feature_indices": protected,
            "protected_feature_codes": [str(palette.codes[index]) for index in protected],
            "kept_codes": [str(palette.codes[index]) for index in used],
            "changed_cells": 0,
            "max_remap_delta_e00": 0.0,
        }

    palette_lab = np.asarray(palette.lab)
    used_lab = palette_lab[used]
    distances = delta_e00(used_lab[:, None, :], used_lab[None, :, :])
    positions = {index: position for position, index in enumerate(used)}
    kept = list(protected)
    if not kept:
        kept = [min(used, key=lambda index: (-counts[index], index))]
    while len(kept) < min(budget, len(used)):
        candidates = [index for index in used if index not in kept]
        scored: list[tuple[float, int]] = []
        for index in candidates:
            minimum = min(float(distances[positions[index], positions[chosen]]) for chosen in kept)
            scored.append((math.sqrt(counts[index]) * minimum, index))
        best_score = max(score for score, _ in scored)
        kept.append(min(index for score, index in scored if score == best_score))

    kept = sorted(set(kept))
    mapping: dict[int, int] = {}
    remap_delta: dict[int, float] = {}
    for source in used:
        if source in kept:
            target = source
        else:
            nearest = min(float(distances[positions[source], positions[target]]) for target in kept)
            target = min(
                target
                for target in kept
                if float(distances[positions[source], positions[target]]) == nearest
            )
        mapping[source] = target
        remap_delta[source] = float(distances[positions[source], positions[target]])

    output = index_grid.copy()
    changed_cells = 0
    for source, target in mapping.items():
        if source == target:
            continue
        selected = active & (index_grid == source)
        changed_cells += int(np.count_nonzero(selected))
        output[selected] = target
    return output, {
        "branch": "protected_weighted_farthest_mard_v1",
        "budget": budget,
        "original_palette_color_count": len(used),
        "final_palette_color_count": len(set(int(value) for value in output[active])),
        "protected_feature_indices": protected,
        "protected_feature_codes": [str(palette.codes[index]) for index in protected],
        "kept_codes": [str(palette.codes[index]) for index in kept],
        "changed_cells": changed_cells,
        "max_remap_delta_e00": round(
            max((remap_delta[source] for source in used if mapping[source] != source), default=0.0),
            8,
        ),
        "remap": {
            str(palette.codes[source]): {
                "target": str(palette.codes[target]),
                "cell_count": counts[source],
                "delta_e00": round(remap_delta[source], 8),
            }
            for source, target in mapping.items()
            if source != target
        },
    }


def _compact_preserving_selected_feature_cells(
    index_grid: np.ndarray,
    active: np.ndarray,
    palette: Any,
    *,
    budget: int,
    feature_metrics: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    selected_mask = np.zeros_like(active, dtype=bool)
    selected_xy: list[list[int]] = []
    for point in feature_metrics.get("selected_xy", []):
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise PatternConversionError("feature selection contains an invalid coordinate")
        x, y = int(point[0]), int(point[1])
        if not (0 <= y < active.shape[0] and 0 <= x < active.shape[1] and active[y, x]):
            raise PatternConversionError("feature selection points outside the active grid")
        selected_mask[y, x] = True
        selected_xy.append([x, y])

    before_compaction = index_grid.copy()
    protected_indices = {int(value) for value in index_grid[selected_mask]}
    output, metrics = _compact_active_palette(
        index_grid,
        active,
        palette,
        budget=budget,
        protected_indices=protected_indices,
    )
    selected_preserved = bool(
        np.array_equal(output[selected_mask], before_compaction[selected_mask])
    )
    if not selected_preserved:
        raise PatternConversionError("palette compaction changed a selected feature cell")
    retention = []
    for x, y in selected_xy:
        before_index = int(before_compaction[y, x])
        after_index = int(output[y, x])
        retention.append(
            {
                "xy": [x, y],
                "before_index": before_index,
                "after_index": after_index,
                "before_code": str(palette.codes[before_index]),
                "after_code": str(palette.codes[after_index]),
                "preserved": before_index == after_index,
            }
        )
    metrics["selected_xy"] = selected_xy
    metrics["selected_feature_cell_retention"] = retention
    metrics["all_selected_feature_cells_preserved"] = selected_preserved
    metrics["sparse_feature_selected_cells"] = int(np.count_nonzero(selected_mask))
    metrics["sparse_feature_colours_preserved_at_selected_cells"] = selected_preserved
    return output, metrics


def _adjacent_four(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1, constant_values=False)
    return padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]


def _external_background(active: np.ndarray) -> np.ndarray:
    inactive = ~active
    count, labels = cv2.connectedComponents(inactive.astype(np.uint8), connectivity=4)
    edge_ids = set(int(value) for value in np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])) if int(value))
    return np.isin(labels, tuple(sorted(edge_ids))) if count > 1 else inactive


def _outline(index_grid: np.ndarray, active: np.ndarray, palette: Any) -> tuple[np.ndarray, dict[str, Any]]:
    output = index_grid.copy()
    exterior = _external_background(active)
    boundary = active & _adjacent_four(exterior)
    core = active & ~_boundary_four(active)
    supported = boundary & _adjacent_four(core)
    palette_oklab = rgb_to_oklab(np.asarray(palette.rgb, dtype=np.uint8))
    palette_chroma = np.linalg.norm(palette_oklab[:, 1:3], axis=1)
    changed = 0
    for y, x in np.argwhere(supported):
        origin = palette_oklab[output[y, x]]
        if origin[0] <= 0.45:
            continue
        eligible = np.flatnonzero((palette_oklab[:, 0] <= 0.45) & (palette_oklab[:, 0] < origin[0]))
        if not len(eligible):
            continue
        target_l = float(np.clip(origin[0] - 0.28, 0.24, 0.40))
        delta_ab = palette_oklab[eligible, 1:3] - origin[1:3]
        delta_l = palette_oklab[eligible, 0] - target_l
        delta_c = palette_chroma[eligible] - np.linalg.norm(origin[1:3])
        score = 8.0 * np.sum(delta_ab * delta_ab, axis=1) + delta_l * delta_l + 0.25 * delta_c * delta_c
        output[y, x] = int(eligible[int(np.argmin(score))])
        changed += 1
    return output, {"boundary_cells": int(np.count_nonzero(boundary)), "supported_boundary_cells": int(np.count_nonzero(supported)), "recolored_cells": changed}


def convert_png(
    image_bytes: bytes,
    *,
    palette: Any,
    mask_bytes: bytes | None = None,
    config: ConverterConfig | None = None,
) -> PatternResult:
    """Convert one semantic image to a deterministic logical bead grid.

    This function performs CPU image processing only. It imports no model or
    CUDA runtime and makes no network or filesystem calls.
    """

    selected_config = config or ConverterConfig()
    selected_config.validate()
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(4)
    rgb, alpha = _decode_image(image_bytes)
    if (
        selected_config.preserve_scaled_pixel_art
        and selected_config.long_axis is None
        and mask_bytes is None
    ):
        preserved = try_convert_scaled_pixel_art(
            rgb,
            alpha,
            palette=palette,
            config=selected_config,
        )
        if preserved is not None:
            return preserved
    raw_mask, mask_source = _resolve_mask(rgb, alpha, mask_bytes, selected_config)
    if selected_config.recipe == "cleanflat_direct_v1":
        clean_mask, mask_metrics = _clean_mask_significant_union(raw_mask)
    else:
        clean_mask, mask_metrics = _clean_mask(raw_mask)
    source_rgba = np.zeros((*clean_mask.shape, 4), dtype=np.uint8)
    source_rgba[..., :3] = rgb
    source_rgba[..., 3] = clean_mask.astype(np.uint8) * 255

    cleanflat_recipe = selected_config.recipe == "cleanflat_direct_v1"
    if cleanflat_recipe:
        flatten_metrics = {
            "mode": "skipped_for_cleanflat_direct_v1",
            "regional_preflattening": False,
        }
        sizing_rgb = rgb
    else:
        flat_rgba, allowed_indices, flatten_metrics = _flatten(rgb, clean_mask, palette, selected_config)
        sizing_rgb = flat_rgba[..., :3]

    if selected_config.long_axis is None:
        long_axis, auto_metrics = _choose_long_axis(sizing_rgb, clean_mask, selected_config.auto_ladder)
    else:
        long_axis, auto_metrics = selected_config.long_axis, {"fixed": True}
    grid_width, grid_height = _derive_axes(clean_mask, long_axis, selected_config.minimum_short_axis)

    if cleanflat_recipe:
        composed_source, composition_metrics = _compose_tight_half_cell(
            source_rgba,
            grid_width,
            grid_height,
            long_axis,
        )
        coverage, source_mean = _area_project(composed_source, grid_width, grid_height)
        active_before = _initial_active(coverage, selected_config.alpha_coverage_threshold)
        active, prune_metrics = _prune_spurs(active_before)
        index_grid = np.full(active.shape, -1, dtype=np.int32)
        index_grid[active] = _nearest_palette(palette, rgb_to_lab(source_mean[active]))
        before_features = index_grid.copy()
        pitch = int(composition_metrics["cell_pitch_pixels"])
        index_grid, feature_metrics = _restore_features(
            index_grid,
            active,
            palette,
            source_mean,
            composed_source,
            pitch,
            "center",
        )
        feature_changed = active & (index_grid != before_features)
        feature_grid = index_grid.copy()
        index_grid, compaction_metrics = _compact_preserving_selected_feature_cells(
            index_grid,
            active,
            palette,
            budget=23,
            feature_metrics=feature_metrics,
        )
        changed_preserved = bool(
            np.array_equal(index_grid[feature_changed], feature_grid[feature_changed])
        )
        compaction_metrics["sparse_feature_cells"] = int(np.count_nonzero(feature_changed))
        compaction_metrics["sparse_feature_colours_preserved_at_changed_cells"] = changed_preserved
        outline_metrics = {
            "disabled": True,
            "reason": "cleanflat_direct_v1_preserves_source_silhouette_without_global_recolouring",
            "recolored_cells": 0,
        }
    else:
        composed_flat, composition_metrics = _compose(flat_rgba, grid_width, grid_height, long_axis)
        coverage, flat_mean = _area_project(composed_flat, grid_width, grid_height)
        active_before = _initial_active(coverage, selected_config.alpha_coverage_threshold)
        active, prune_metrics = _prune_spurs(active_before)
        allowed = np.asarray(sorted(allowed_indices), dtype=np.int32)
        if not len(allowed):
            raise PatternConversionError("flattening produced no palette colors")
        chosen = allowed[np.argmin(delta_e00(rgb_to_lab(flat_mean[active])[:, None, :], np.asarray(palette.lab)[allowed][None, :, :]), axis=1)]
        index_grid = np.full(active.shape, -1, dtype=np.int32)
        index_grid[active] = chosen
        composed_source, _ = _compose(source_rgba, grid_width, grid_height, long_axis)
        _, source_mean = _area_project(composed_source, grid_width, grid_height)
        pitch = int(composition_metrics["cell_pitch_pixels"])
        index_grid, feature_metrics = _restore_features(index_grid, active, palette, source_mean, composed_source, pitch, selected_config.feature_mode)
        compaction_metrics = {"disabled": True, "reason": "legacy_semantic_v1"}
        if selected_config.add_one_cell_outline:
            index_grid, outline_metrics = _outline(index_grid, active, palette)
        else:
            outline_metrics = {"disabled": True, "recolored_cells": 0}

    logical = np.zeros((*active.shape, 4), dtype=np.uint8)
    logical[active, :3] = np.asarray(palette.rgb, dtype=np.uint8)[index_grid[active]]
    logical[active, 3] = 255
    code_grid = tuple(tuple(None if not active[y, x] else str(palette.codes[index_grid[y, x]]) for x in range(grid_width)) for y in range(grid_height))
    cell_pixels = selected_config.render_cell_pixels or max(8, min(24, 768 // long_axis))
    sprite_png, transparent_png, light_grid_png = render_products(logical, cell_pixels)
    metrics: dict[str, Any] = {
        "schema_id": "BEAN_CPU_PATTERN_CONVERTER_V1",
        "route": "semantic_cpu_pattern_cleanflat_direct_v1" if cleanflat_recipe else "semantic_cpu_pattern_v1",
        "recipe": selected_config.recipe,
        "cpu_only": True,
        "model_calls": 0,
        "gpu_calls": 0,
        "network_calls": 0,
        "input_dimensions_wh": [int(rgb.shape[1]), int(rgb.shape[0])],
        "mask": mask_source | mask_metrics,
        "flatten": flatten_metrics,
        "auto_grid": auto_metrics,
        "grid_dimensions_wh": [grid_width, grid_height],
        "long_axis": long_axis,
        "composition": composition_metrics,
        "alpha_coverage_threshold": selected_config.alpha_coverage_threshold,
        "active_cells_before_prune": int(np.count_nonzero(active_before)),
        "active_cells": int(np.count_nonzero(active)),
        "prune": prune_metrics,
        "features": feature_metrics,
        "palette_compaction": compaction_metrics,
        "outline": outline_metrics,
        "palette_color_count": int(len(set(int(value) for value in index_grid[active]))),
        "render_cell_pixels": cell_pixels,
    }
    return PatternResult(
        logical_rgba=logical,
        code_grid=code_grid,
        grid_width=grid_width,
        grid_height=grid_height,
        long_axis=long_axis,
        sprite_png=sprite_png,
        transparent_png=transparent_png,
        light_grid_png=light_grid_png,
        metrics=metrics,
    )
