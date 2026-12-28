"""
sample_assets.py
----------------
Generates a crisp, colorful built-in demo image (in memory as PNG bytes) so
the Streamlit dashboard works immediately before a user uploads their own file.

Combines smooth gradients, sharp geometric edges, diagonal bars, concentric
ripples, and a checkerboard patch — ideal for showing how SVD captures global
structure at low K and high-frequency detail as K increases.
"""

from __future__ import annotations

import io
import numpy as np
from PIL import Image, ImageDraw


def generate_sample_image_bytes(width: int = 512, height: int = 384) -> bytes:
    """Return PNG bytes for a synthetic geometric test image."""
    y = np.linspace(0, 1, height)[:, None]
    x = np.linspace(0, 1, width)[None, :]

    # Smooth RGB background gradient
    r = 36 + 185 * x + 26 * np.sin(2 * np.pi * y)
    g = 62 + 148 * y + 22 * np.cos(2 * np.pi * x)
    b = 132 + 102 * (1 - x) * (0.55 + 0.45 * y)
    rgb = np.stack([r, g, b], axis=2)

    # Concentric ripple in bottom-left
    cx, cy = width * 0.25, height * 0.68
    dist = np.sqrt(
        (np.arange(width)[None, :] - cx) ** 2 + (np.arange(height)[:, None] - cy) ** 2
    )
    ripple = 28 * np.sin(dist / 6.0) * np.exp(-dist / 130.0)
    rgb = np.clip(rgb + ripple[:, :, None], 0, 255).astype(np.uint8)

    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)

    # Framed circle (top-left)
    draw.rectangle([28, 28, 194, 162], fill=(247, 248, 252), outline=(22, 26, 38), width=4)
    draw.ellipse([54, 48, 168, 142], fill=(225, 68, 62), outline=(22, 26, 38), width=3)

    # High-frequency checkerboard (top-right)
    start_x, start_y, cell = 310, 28, 22
    for row in range(6):
        for col in range(8):
            color = (247, 248, 252) if (row + col) % 2 == 0 else (24, 30, 46)
            x0, y0 = start_x + col * cell, start_y + row * cell
            draw.rectangle([x0, y0, x0 + cell, y0 + cell], fill=color)

    # Diagonal bars and triangle (bottom-right)
    draw.polygon(
        [(264, 326), (366, 186), (474, 326)],
        fill=(246, 190, 46),
        outline=(22, 26, 38),
        width=3,
    )
    for i in range(5):
        y_line = 206 + i * 24
        draw.line([(212, y_line), (304, y_line - 36)], fill=(255, 255, 255), width=5)

    draw.ellipse([342, 252, 388, 298], fill=(38, 126, 196), outline=(255, 255, 255), width=3)

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()
