"""Enhancement: CLAHE on the lightness channel."""


from __future__ import annotations

from typing import Any


def enhance(img: Any) -> Any:
    """Return img with CLAHE applied to L in LAB (clipLimit=2.0, tiles 8x8).

    Applied per crop before saving. Pass ``apply_enhance=False`` to
    ``crops.build_crops`` to keep an unenhanced copy for experiment E5.
    """
    if img is None:
        raise ValueError("enhance got an empty image")

    import cv2
    import numpy as np

    if not isinstance(img, np.ndarray):
        raise TypeError("enhance expects a NumPy image array")
    if img.size == 0:
        raise ValueError("enhance got an empty image")
    if img.dtype != np.uint8:
        raise ValueError(f"enhance expects uint8 images, got {img.dtype}")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(
            f"enhance expects an HxWx3 BGR image, got shape {getattr(img, 'shape', None)}"
        )
    if img.shape[0] < 1 or img.shape[1] < 1:
        raise ValueError("enhance expects an image with positive width and height")

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lightness = clahe.apply(lightness)
    return cv2.cvtColor(cv2.merge([lightness, a, b]), cv2.COLOR_LAB2BGR)
