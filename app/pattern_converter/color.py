from __future__ import annotations

import numpy as np


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    value = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
    x = (linear[..., 0] * 0.4124 + linear[..., 1] * 0.3576 + linear[..., 2] * 0.1805) / 0.95047
    y = linear[..., 0] * 0.2126 + linear[..., 1] * 0.7152 + linear[..., 2] * 0.0722
    z = (linear[..., 0] * 0.0193 + linear[..., 1] * 0.1192 + linear[..., 2] * 0.9505) / 1.08883
    xyz = np.stack([x, y, z], axis=-1)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def rgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    value = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
    l = 0.4122214708 * linear[..., 0] + 0.5363325363 * linear[..., 1] + 0.0514459929 * linear[..., 2]
    m = 0.2119034982 * linear[..., 0] + 0.6806995451 * linear[..., 1] + 0.1073969566 * linear[..., 2]
    s = 0.0883024619 * linear[..., 0] + 0.2817188376 * linear[..., 1] + 0.6299787005 * linear[..., 2]
    l_, m_, s_ = np.cbrt(l), np.cbrt(m), np.cbrt(s)
    return np.stack([
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    ], axis=-1)


def delta_e00(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    left = np.asarray(lab1, dtype=np.float64)
    right = np.asarray(lab2, dtype=np.float64)
    l1, a1, b1 = left[..., 0], left[..., 1], left[..., 2]
    l2, a2, b2 = right[..., 0], right[..., 1], right[..., 2]
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    avg_c = (c1 + c2) / 2.0
    avg_c7 = avg_c**7
    g = 0.5 * (1.0 - np.sqrt(avg_c7 / (avg_c7 + 25.0**7)))
    a1p, a2p = (1.0 + g) * a1, (1.0 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.mod(np.degrees(np.arctan2(b1, a1p)), 360.0)
    h2p = np.mod(np.degrees(np.arctan2(b2, a2p)), 360.0)
    delta_lp, delta_cp = l2 - l1, c2p - c1p
    dh = h2p - h1p
    dh = np.where(dh > 180.0, dh - 360.0, np.where(dh < -180.0, dh + 360.0, dh))
    dh = np.where(c1p * c2p == 0.0, 0.0, dh)
    delta_hp = 2.0 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh / 2.0))
    avg_lp, avg_cp = (l1 + l2) / 2.0, (c1p + c2p) / 2.0
    direct = (h1p + h2p) / 2.0
    wrapped = np.where(h1p + h2p < 360.0, (h1p + h2p + 360.0) / 2.0, (h1p + h2p - 360.0) / 2.0)
    avg_hp = np.where(c1p * c2p == 0.0, h1p + h2p, np.where(np.abs(h1p - h2p) <= 180.0, direct, wrapped))
    t = 1.0 - 0.17 * np.cos(np.radians(avg_hp - 30.0)) + 0.24 * np.cos(np.radians(2.0 * avg_hp)) + 0.32 * np.cos(np.radians(3.0 * avg_hp + 6.0)) - 0.20 * np.cos(np.radians(4.0 * avg_hp - 63.0))
    delta_theta = 30.0 * np.exp(-((avg_hp - 275.0) / 25.0) ** 2)
    avg_cp7 = avg_cp**7
    rc = 2.0 * np.sqrt(avg_cp7 / (avg_cp7 + 25.0**7))
    sl = 1.0 + (0.015 * (avg_lp - 50.0) ** 2) / np.sqrt(20.0 + (avg_lp - 50.0) ** 2)
    sc, sh = 1.0 + 0.045 * avg_cp, 1.0 + 0.015 * avg_cp * t
    rt = -np.sin(np.radians(2.0 * delta_theta)) * rc
    lt, ct, ht = delta_lp / sl, delta_cp / sc, delta_hp / sh
    return np.sqrt(np.maximum(0.0, lt * lt + ct * ct + ht * ht + rt * ct * ht))

