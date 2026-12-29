"""Run an exported policy with numpy and onnxruntime only (no torch): pre/post-processing
that reproduces the checkpoint's LeRobot processors, and the ONNX Runtime session."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from viewshift.task_input import STATE_DIM, one_hot


def _apply(x: np.ndarray, e: dict, eps: float, inverse: bool) -> np.ndarray:
    """Same arithmetic as lerobot's _NormalizationMixin._apply_transform, in float32."""
    if e["mode"] == "IDENTITY":
        return x
    f = lambda k: np.asarray(e[k], dtype=np.float32)
    if e["mode"] == "MEAN_STD":
        mean, std = f("mean"), f("std")
        return x * std + mean if inverse else (x - mean) / (std + np.float32(eps))
    lo, hi = f("min"), f("max")
    denom = np.where(hi - lo == 0, np.float32(eps), hi - lo).astype(np.float32)
    return (x + 1) / 2 * denom + lo if inverse else 2 * (x - lo) / denom - 1


def numpy_pre(obs: dict, norm: dict) -> dict[str, np.ndarray]:
    """obs as evaluate.policy_obs gives it (HWC uint8 images, 8 state values, task_id)."""
    eps, out = norm["eps"], {}
    for c in norm["cameras"]:
        img = np.ascontiguousarray(obs[c].transpose(2, 0, 1)[None]).astype(np.float32) / 255
        out[c] = _apply(img, norm["inputs"][c], eps, inverse=False).astype(np.float32)
    state = np.asarray(obs["state"], dtype=np.float32)
    if norm["state_dim"] == STATE_DIM:
        state = np.concatenate([state, one_hot(obs["task_id"])]).astype(np.float32)
    out["state"] = _apply(state[None], norm["inputs"]["state"], eps, inverse=False)
    out["state"] = out["state"].astype(np.float32)
    return out


def numpy_post(actions: np.ndarray, norm: dict) -> np.ndarray:
    return _apply(actions, norm["action"], norm["eps"], inverse=True).astype(np.float32)


def session(out_dir: Path, threads: int | None = None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(str(Path(out_dir) / "policy.onnx"), so,
                                providers=["CPUExecutionProvider"])
