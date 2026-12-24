"""LIBERO helpers: environments, init states, demo files, and the 8-dim robot state.

Simulator imports are lazy so the Pi (no LIBERO install) can import this module.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

HF_DEMOS_REPO = "yifengzhu-hf/LIBERO-datasets"


def quat2axisangle(quat_xyzw: np.ndarray) -> np.ndarray:
    """robosuite 1.4.0 transform_utils.quat2axisangle, without mutating the input."""
    q = np.asarray(quat_xyzw, dtype=np.float64).copy()
    q[3] = min(1.0, max(-1.0, q[3]))
    den = math.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return q[:3] * 2.0 * math.acos(q[3]) / den


def obs_to_state(obs: dict) -> np.ndarray:
    """eef position (3), eef orientation as axis-angle (3), gripper qpos (2) -> float32 (8,)."""
    return np.concatenate(
        [
            np.asarray(obs["robot0_eef_pos"], dtype=np.float64),
            quat2axisangle(obs["robot0_eef_quat"]),
            np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64),
        ]
    ).astype(np.float32)


def horizon_from_lengths(lengths: list[int]) -> int:
    """Evaluation horizon: longest demonstration x 1.2, rounded up to a multiple of 10."""
    return int(math.ceil(max(lengths) * 1.2 / 10.0) * 10)


def _suite(suite: str):
    from libero.libero import benchmark

    return benchmark.get_benchmark_dict()[suite]()


def get_init_states(suite: str, task_id: int) -> np.ndarray:
    return _suite(suite).get_task_init_states(task_id)


def task_language(suite: str, task_id: int) -> str:
    return _suite(suite).get_task(task_id).language


def make_env(suite: str, task_id: int, size: int = 128):
    """OffScreenRenderEnv for one task, agentview + wrist cameras at size x size."""
    import os

    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task = _suite(suite).get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    return OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=size, camera_widths=size)


def download_demos(suite: str, root: Path) -> Path:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=HF_DEMOS_REPO, repo_type="dataset", allow_patterns=f"{suite}/*", local_dir=root
    )
    return Path(root) / suite


def demo_files(suite: str, root: Path) -> list[Path]:
    """Demo HDF5 files of a suite, in the suite's task order (task_id = index)."""
    files = {p.name: p for p in (Path(root) / suite).glob("*_demo.hdf5")}
    order = [_suite(suite).get_task(i).bddl_file.replace(".bddl", "_demo.hdf5")
             for i in range(_suite(suite).n_tasks)]
    missing = [n for n in order if n not in files]
    if missing:
        raise FileNotFoundError(f"missing demo files: {missing}")
    return [files[n] for n in order]
