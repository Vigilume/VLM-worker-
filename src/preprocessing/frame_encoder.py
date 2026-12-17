"""Resize (keep aspect ratio, longest side <= MAX_IMAGE_SIDE) and JPEG-encode frames."""
from __future__ import annotations

import io

from PIL import Image


def fit_within(width: int, height: int, max_side: int) -> tuple[int, int]:
    """Return the downscaled size whose longest side is <= max_side (never upscales)."""
    longest = max(width, height)
    if longest <= max_side:
        return width, height
    scale = max_side / float(longest)
    return max(1, round(width * scale)), max(1, round(height * scale))


class FrameEncoder:
    def __init__(self, max_image_side: int = 896, jpeg_quality: int = 92) -> None:
        self.max_image_side = max_image_side
        self.jpeg_quality = jpeg_quality

    def resize_and_encode(self, image: Image.Image) -> bytes:
        if image.mode != "RGB":
            image = image.convert("RGB")
        size = fit_within(image.width, image.height, self.max_image_side)
        if size != (image.width, image.height):
            image = image.resize(size, Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=self.jpeg_quality)
        return buffer.getvalue()
