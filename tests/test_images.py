import numpy as np
import pytest

from viewshift.images import to_policy_image


def test_to_policy_image_flip():
    raw = np.zeros((2, 2, 3), dtype=np.uint8)
    raw[0, 0] = [1, 0, 0]  # top-left
    raw[1, 1] = [0, 0, 9]  # bottom-right
    out = to_policy_image(raw)
    assert out.shape == (2, 2, 3) and out.dtype == np.uint8
    # robosuite offscreen frames are upside down; the policy convention rotates them 180 degrees
    assert out[1, 1].tolist() == [1, 0, 0]
    assert out[0, 0].tolist() == [0, 0, 9]


def test_to_policy_image_contiguous():
    out = to_policy_image(np.zeros((128, 128, 3), dtype=np.uint8))
    assert out.flags["C_CONTIGUOUS"]


def test_to_policy_image_rejects_float():
    with pytest.raises(TypeError):
        to_policy_image(np.zeros((4, 4, 3), dtype=np.float32))
