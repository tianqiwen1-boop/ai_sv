from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw


def _png(image: Image.Image) -> bytes:
    output = io.BytesIO()
    image.save(output, format="PNG", optimize=False, compress_level=6)
    return output.getvalue()


def render_products(logical_rgba: np.ndarray, cell_pixels: int) -> tuple[bytes, bytes, bytes]:
    logical = np.asarray(logical_rgba, dtype=np.uint8)
    height, width = logical.shape[:2]
    source = Image.fromarray(logical, mode="RGBA")
    scaled = source.resize((width * cell_pixels, height * cell_pixels), Image.Resampling.NEAREST)
    white = Image.new("RGBA", scaled.size, "white")
    white.alpha_composite(scaled)
    sprite = white.convert("RGB")

    grid = sprite.copy()
    draw = ImageDraw.Draw(grid)
    line = (210, 214, 220)
    for x in range(width + 1):
        px = min(grid.width - 1, x * cell_pixels)
        draw.line((px, 0, px, grid.height - 1), fill=line, width=1)
    for y in range(height + 1):
        py = min(grid.height - 1, y * cell_pixels)
        draw.line((0, py, grid.width - 1, py), fill=line, width=1)
    return _png(sprite), _png(scaled), _png(grid)
