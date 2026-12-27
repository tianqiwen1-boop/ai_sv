"""Strict, immutable access to the product's 291-colour MARD palette.

The canonical source is ``colorSystemMapping.json`` from the reference client.
This module deliberately owns no fallback palette: a malformed or unexpected
source must fail loudly instead of silently changing colour identities.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np


MARD291_REFERENCE_SHA256 = (
    "eb24997c62073e68f5c821a86f2f4ec75cc19825bec90b812f4dca4a61c75047"
)
MARD291_BUNDLED_SHA256 = (
    "3cc71bc91eab7aadbd7356f14dc46799f61daf2bfa07b3a5e4d496b7579534a4"
)

_HEX_RE = re.compile(r"^#[0-9A-F]{6}$")
_MARD_CODE_RE = re.compile(r"^([A-Z]+)([0-9]+)$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_EXPECTED_COLOUR_COUNT = 291
_CIEDE2000_CHUNK_SIZE = 512


class PaletteValidationError(ValueError):
    """Raised when a palette source violates the MARD291 contract."""


@dataclass(frozen=True, slots=True)
class MardColor:
    """One immutable MARD colour identity."""

    code: str
    hex_code: str
    rgb: tuple[int, int, int]

    def __post_init__(self) -> None:
        if _MARD_CODE_RE.fullmatch(self.code) is None:
            raise PaletteValidationError(f"Invalid MARD code: {self.code!r}")
        if _HEX_RE.fullmatch(self.hex_code) is None:
            raise PaletteValidationError(f"Invalid HEX colour: {self.hex_code!r}")
        if len(self.rgb) != 3 or any(
            isinstance(channel, bool)
            or not isinstance(channel, int)
            or not 0 <= channel <= 255
            for channel in self.rgb
        ):
            raise PaletteValidationError(f"Invalid RGB colour for {self.code}: {self.rgb!r}")

    @property
    def hex(self) -> str:
        """Compatibility-friendly alias for :attr:`hex_code`."""

        return self.hex_code


@dataclass(frozen=True, slots=True, eq=False)
class MardPalette:
    """Immutable MARD palette plus vectorised colour-matching data.

    ``rgb`` is ``(N, 3) uint8`` and ``lab`` is ``(N, 3) float64``.  Both
    arrays are backed by immutable ``bytes`` objects, so callers cannot turn
    their write flag back on and mutate shared palette state.
    """

    colors: tuple[MardColor, ...]
    codes: tuple[str, ...]
    rgb: np.ndarray
    lab: np.ndarray
    source_sha256: str

    def __post_init__(self) -> None:
        colors = tuple(self.colors)
        codes = tuple(self.codes)
        count = len(colors)

        if count != _EXPECTED_COLOUR_COUNT:
            raise PaletteValidationError(
                f"MARD palette must contain exactly {_EXPECTED_COLOUR_COUNT} colours; "
                f"got {count}"
            )
        if codes != tuple(color.code for color in colors):
            raise PaletteValidationError("Palette codes do not match the colour records")

        rgb = np.asarray(self.rgb)
        lab = np.asarray(self.lab)
        if rgb.shape != (count, 3) or rgb.dtype != np.dtype(np.uint8):
            raise PaletteValidationError(
                f"rgb must have shape ({count}, 3) and dtype uint8; "
                f"got {rgb.shape} {rgb.dtype}"
            )
        if lab.shape != (count, 3) or lab.dtype != np.dtype(np.float64):
            raise PaletteValidationError(
                f"lab must have shape ({count}, 3) and dtype float64; "
                f"got {lab.shape} {lab.dtype}"
            )
        expected_rgb = np.asarray([color.rgb for color in colors], dtype=np.uint8)
        if not np.array_equal(rgb, expected_rgb):
            raise PaletteValidationError("Palette RGB array does not match colour records")
        if not np.all(np.isfinite(lab)):
            raise PaletteValidationError("Palette Lab array contains a non-finite value")
        if _SHA256_RE.fullmatch(self.source_sha256) is None:
            raise PaletteValidationError("source_sha256 must be a 64-character hex digest")

        object.__setattr__(self, "colors", colors)
        object.__setattr__(self, "codes", codes)
        object.__setattr__(self, "rgb", _immutable_array(rgb, np.uint8))
        object.__setattr__(self, "lab", _immutable_array(lab, np.float64))
        object.__setattr__(self, "source_sha256", self.source_sha256.lower())

    def __len__(self) -> int:
        return len(self.colors)

    @property
    def hex_codes(self) -> tuple[str, ...]:
        return tuple(color.hex_code for color in self.colors)

    def nearest_indices(self, lab_values: np.ndarray) -> np.ndarray:
        """Return palette indices nearest to Lab values by CIEDE2000.

        The input may have any leading dimensions and must end in three Lab
        channels.  The returned ``np.intp`` array has the same leading shape.
        Ties resolve deterministically to the first naturally ordered MARD
        code.
        """

        values = np.asarray(lab_values, dtype=np.float64)
        if values.ndim == 0 or values.shape[-1] != 3:
            raise ValueError(
                f"lab_values must have a final dimension of 3; got {values.shape}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("lab_values must contain only finite values")

        output_shape = values.shape[:-1]
        flattened = values.reshape(-1, 3)
        nearest = np.empty(flattened.shape[0], dtype=np.intp)
        for start in range(0, flattened.shape[0], _CIEDE2000_CHUNK_SIZE):
            stop = min(start + _CIEDE2000_CHUNK_SIZE, flattened.shape[0])
            distances = _ciede2000_distance_matrix(flattened[start:stop], self.lab)
            nearest[start:stop] = np.argmin(distances, axis=1)
        return nearest.reshape(output_shape)

    def nearest_rgb_indices(self, rgb_values: np.ndarray) -> np.ndarray:
        """Map sRGB values in the 0..255 range to MARD indices by CIEDE2000."""

        return self.nearest_indices(rgb_to_lab(rgb_values))


def load_mard291(
    path: Path,
    expected_sha256: str | None = None,
) -> MardPalette:
    """Load and strictly validate the canonical HEX-to-MARD JSON mapping.

    JSON object insertion order is not used as palette identity.  Records are
    normalised to natural MARD-code order (A01, A02, ..., ZG8).

    Args:
        path: Path to ``colorSystemMapping.json``.
        expected_sha256: Optional SHA-256 pin for the exact source bytes.
    """

    source_path = Path(path)
    raw = source_path.read_bytes()
    actual_sha256 = hashlib.sha256(raw).hexdigest()

    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or _SHA256_RE.fullmatch(
            expected_sha256
        ) is None:
            raise PaletteValidationError(
                "expected_sha256 must be a 64-character hexadecimal digest"
            )
        if not hmac.compare_digest(actual_sha256, expected_sha256.lower()):
            raise PaletteValidationError(
                "MARD291 source SHA-256 mismatch: "
                f"expected {expected_sha256.lower()}, got {actual_sha256}"
            )

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PaletteValidationError("MARD291 source must be UTF-8 JSON") from exc
    try:
        document = json.loads(text, object_pairs_hook=_reject_duplicate_json_keys)
    except (json.JSONDecodeError, PaletteValidationError) as exc:
        if isinstance(exc, PaletteValidationError):
            raise
        raise PaletteValidationError(f"Invalid MARD291 JSON: {exc}") from exc

    if not isinstance(document, dict):
        raise PaletteValidationError("MARD291 JSON root must be an object")
    if len(document) != _EXPECTED_COLOUR_COUNT:
        raise PaletteValidationError(
            f"MARD291 JSON must contain exactly {_EXPECTED_COLOUR_COUNT} HEX entries; "
            f"got {len(document)}"
        )

    colors: list[MardColor] = []
    for hex_code, brand_mapping in document.items():
        if not isinstance(hex_code, str) or _HEX_RE.fullmatch(hex_code) is None:
            raise PaletteValidationError(
                f"Palette key must be uppercase #RRGGBB; got {hex_code!r}"
            )
        if not isinstance(brand_mapping, dict):
            raise PaletteValidationError(f"Palette entry {hex_code} must be an object")
        code = brand_mapping.get("MARD")
        if not isinstance(code, str) or _MARD_CODE_RE.fullmatch(code) is None:
            raise PaletteValidationError(
                f"Palette entry {hex_code} has invalid or missing MARD code: {code!r}"
            )
        rgb = tuple(int(hex_code[offset : offset + 2], 16) for offset in (1, 3, 5))
        colors.append(MardColor(code=code, hex_code=hex_code, rgb=rgb))

    colors.sort(key=lambda color: _natural_mard_key(color.code))
    frozen_colors = tuple(colors)
    codes = tuple(color.code for color in frozen_colors)
    hex_codes = tuple(color.hex_code for color in frozen_colors)
    rgb_tuples = tuple(color.rgb for color in frozen_colors)

    _require_unique(codes, "MARD code")
    _require_unique(hex_codes, "HEX colour")
    _require_unique(rgb_tuples, "RGB colour")
    if codes[0] != "A01" or codes[-1] != "ZG8":
        raise PaletteValidationError(
            f"MARD natural order must run from A01 to ZG8; got {codes[0]} to {codes[-1]}"
        )

    rgb = np.asarray(rgb_tuples, dtype=np.uint8)
    lab = rgb_to_lab(rgb)
    return MardPalette(
        colors=frozen_colors,
        codes=codes,
        rgb=rgb,
        lab=np.asarray(lab, dtype=np.float64),
        source_sha256=actual_sha256,
    )


def load_bundled_mard291() -> MardPalette:
    """Load the product-bundled, checksum-pinned MARD291 snapshot."""

    return load_mard291(
        Path(__file__).with_name("mard291.json"),
        expected_sha256=MARD291_BUNDLED_SHA256,
    )


def rgb_to_lab(rgb_values: np.ndarray) -> np.ndarray:
    """Convert sRGB (0..255) values to CIE Lab using the D65 white point."""

    rgb = np.asarray(rgb_values, dtype=np.float64)
    if rgb.ndim == 0 or rgb.shape[-1] != 3:
        raise ValueError(f"rgb_values must have a final dimension of 3; got {rgb.shape}")
    if not np.all(np.isfinite(rgb)):
        raise ValueError("rgb_values must contain only finite values")
    if np.any(rgb < 0.0) or np.any(rgb > 255.0):
        raise ValueError("rgb_values must stay within the inclusive 0..255 range")

    srgb = rgb / 255.0
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        ((srgb + 0.055) / 1.055) ** 2.4,
    )
    transform = np.asarray(
        (
            (0.4124564, 0.3575761, 0.1804375),
            (0.2126729, 0.7151522, 0.0721750),
            (0.0193339, 0.1191920, 0.9503041),
        ),
        dtype=np.float64,
    )
    xyz = linear @ transform.T
    xyz /= np.asarray((0.95047, 1.0, 1.08883), dtype=np.float64)

    delta = 6.0 / 29.0
    threshold = delta**3
    f_xyz = np.where(
        xyz > threshold,
        np.cbrt(xyz),
        xyz / (3.0 * delta**2) + 4.0 / 29.0,
    )
    lab = np.empty_like(f_xyz, dtype=np.float64)
    lab[..., 0] = 116.0 * f_xyz[..., 1] - 16.0
    lab[..., 1] = 500.0 * (f_xyz[..., 0] - f_xyz[..., 1])
    lab[..., 2] = 200.0 * (f_xyz[..., 1] - f_xyz[..., 2])
    return lab


def _reject_duplicate_json_keys(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PaletteValidationError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _natural_mard_key(code: str) -> tuple[str, int, int, str]:
    match = _MARD_CODE_RE.fullmatch(code)
    if match is None:  # Guarded by MardColor; retained for local type safety.
        raise PaletteValidationError(f"Invalid MARD code: {code!r}")
    prefix, number = match.groups()
    return prefix, int(number), len(number), code


def _require_unique(values: Iterable[Any], label: str) -> None:
    sequence = tuple(values)
    if len(set(sequence)) != len(sequence):
        raise PaletteValidationError(f"MARD291 contains a duplicate {label}")


def _immutable_array(values: np.ndarray, dtype: np.dtype[Any]) -> np.ndarray:
    contiguous = np.ascontiguousarray(values, dtype=dtype)
    immutable = np.frombuffer(contiguous.tobytes(order="C"), dtype=contiguous.dtype)
    return immutable.reshape(contiguous.shape)


def _ciede2000_distance_matrix(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Compute all pairwise CIEDE2000 distances between two Lab matrices."""

    left = np.asarray(lab1, dtype=np.float64)[:, None, :]
    right = np.asarray(lab2, dtype=np.float64)[None, :, :]

    l1, a1, b1 = left[..., 0], left[..., 1], left[..., 2]
    l2, a2, b2 = right[..., 0], right[..., 1], right[..., 2]

    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    c_bar = (c1 + c2) / 2.0
    c_bar_7 = c_bar**7
    g = 0.5 * (1.0 - np.sqrt(c_bar_7 / (c_bar_7 + 25.0**7)))

    a1_prime = (1.0 + g) * a1
    a2_prime = (1.0 + g) * a2
    c1_prime = np.hypot(a1_prime, b1)
    c2_prime = np.hypot(a2_prime, b2)
    h1_prime = np.mod(np.degrees(np.arctan2(b1, a1_prime)), 360.0)
    h2_prime = np.mod(np.degrees(np.arctan2(b2, a2_prime)), 360.0)

    delta_l_prime = l2 - l1
    delta_c_prime = c2_prime - c1_prime
    delta_h_angle = h2_prime - h1_prime
    chroma_product_is_zero = (c1_prime * c2_prime) == 0.0
    delta_h_angle = np.where(chroma_product_is_zero, 0.0, delta_h_angle)
    delta_h_angle = np.where(delta_h_angle > 180.0, delta_h_angle - 360.0, delta_h_angle)
    delta_h_angle = np.where(delta_h_angle < -180.0, delta_h_angle + 360.0, delta_h_angle)
    delta_h_prime = 2.0 * np.sqrt(c1_prime * c2_prime) * np.sin(
        np.radians(delta_h_angle / 2.0)
    )

    l_bar_prime = (l1 + l2) / 2.0
    c_bar_prime = (c1_prime + c2_prime) / 2.0
    hue_difference = np.abs(h1_prime - h2_prime)
    h_bar_prime = (h1_prime + h2_prime) / 2.0
    h_bar_prime = np.where(
        chroma_product_is_zero,
        h1_prime + h2_prime,
        h_bar_prime,
    )
    h_bar_prime = np.where(
        (~chroma_product_is_zero) & (hue_difference > 180.0) & ((h1_prime + h2_prime) < 360.0),
        (h1_prime + h2_prime + 360.0) / 2.0,
        h_bar_prime,
    )
    h_bar_prime = np.where(
        (~chroma_product_is_zero) & (hue_difference > 180.0) & ((h1_prime + h2_prime) >= 360.0),
        (h1_prime + h2_prime - 360.0) / 2.0,
        h_bar_prime,
    )

    t = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_prime - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_prime))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_prime + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_prime - 63.0))
    )
    delta_theta = 30.0 * np.exp(-((h_bar_prime - 275.0) / 25.0) ** 2)
    c_bar_prime_7 = c_bar_prime**7
    r_c = 2.0 * np.sqrt(c_bar_prime_7 / (c_bar_prime_7 + 25.0**7))
    l_offset_squared = (l_bar_prime - 50.0) ** 2
    s_l = 1.0 + 0.015 * l_offset_squared / np.sqrt(20.0 + l_offset_squared)
    s_c = 1.0 + 0.045 * c_bar_prime
    s_h = 1.0 + 0.015 * c_bar_prime * t
    r_t = -np.sin(np.radians(2.0 * delta_theta)) * r_c

    l_term = delta_l_prime / s_l
    c_term = delta_c_prime / s_c
    h_term = delta_h_prime / s_h
    squared_distance = l_term**2 + c_term**2 + h_term**2 + r_t * c_term * h_term
    return np.sqrt(np.maximum(squared_distance, 0.0))


__all__ = [
    "MARD291_BUNDLED_SHA256",
    "MARD291_REFERENCE_SHA256",
    "MardColor",
    "MardPalette",
    "PaletteValidationError",
    "load_bundled_mard291",
    "load_mard291",
    "rgb_to_lab",
]
