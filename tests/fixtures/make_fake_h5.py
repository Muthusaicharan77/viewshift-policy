"""Synthetic LIBERO-style demo file: data/demo_<i>/{actions, states}, model_file attr."""

from pathlib import Path

import numpy as np


def make_fake_h5(path: Path, lengths=(15, 30)) -> Path:
    import h5py

    with h5py.File(path, "w") as h:
        data = h.create_group("data")
        for i, n in enumerate(lengths):
            g = data.create_group(f"demo_{i}")
            g.create_dataset("actions", data=np.zeros((n, 7), dtype=np.float64))
            g.create_dataset("states", data=np.zeros((n, 10), dtype=np.float64))
            g.attrs["model_file"] = "<mujoco/>"
            g.attrs["num_samples"] = n
    return path
