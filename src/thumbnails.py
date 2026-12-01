"""Render JPEG renditions of album photos."""

import cv2
import numpy as np


def render_thumbnail_image(image: np.ndarray, w: int) -> bytes:
    """Fit the longest edge within w pixels without upscaling."""
    if image is None or image.size == 0:
        raise ValueError("Cannot read image.")
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest > w:
        scale = w / longest
        new_width = min(w, max(1, int(round(width * scale))))
        new_height = min(w, max(1, int(round(height * scale))))
        image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise RuntimeError("Cannot encode JPEG rendition.")
    return encoded.tobytes()


def render_thumbnail_bytes(contents: bytes, w: int) -> bytes:
    """Decode the original bytes and render a JPEG rendition."""
    if not contents:
        raise ValueError("Cannot read image.")
    image = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR)
    return render_thumbnail_image(image, w)
