"""The one image convention shared by dataset rendering and live evaluation."""

from __future__ import annotations

import numpy as np


def to_policy_image(raw: np.ndarray) -> np.ndarray:
    """robosuite offscreen render (upside down, HWC uint8 RGB) -> upright HWC uint8, contiguous."""
    if raw.dtype != np.uint8:
        raise TypeError(f"expected uint8 image, got {raw.dtype}")
    return np.ascontiguousarray(raw[::-1, ::-1])
