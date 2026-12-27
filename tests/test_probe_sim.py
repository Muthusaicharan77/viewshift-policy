"""Simulation test for the probe's frame collection. Run on Kaggle: pytest -m sim."""

import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = [
    pytest.mark.sim,
    pytest.mark.skipif("LIBERO_DATA" not in os.environ, reason="set LIBERO_DATA (Kaggle only)"),
]

DATA = Path(os.environ.get("LIBERO_DATA", "/nonexistent"))


def test_collect_shapes_labels_and_views():
    from viewshift.gl import setup_gpu_egl

    setup_gpu_egl()
    from viewshift.camera import V
    from viewshift.libero_io import download_demos
    from viewshift.probe import collect

    download_demos("libero_spatial", DATA)
    d = collect("libero_spatial", DATA, [0], [45], [V(0, 0), V(0, 15)], stride=40)
    n = len(d["labels"])
    assert n >= 2 and d["images"].shape == (2, n, 128, 128, 3)
    assert d["labels"].shape == (n, 12) and set(d["demo"]) == {45} and set(d["task"]) == {0}
    # objects sit on the table, above the floor; the two views see different pictures
    assert (d["labels"][:, 2::3] > 0).all()
    assert np.abs(d["images"][0].astype(int) - d["images"][1]).mean() > 5
