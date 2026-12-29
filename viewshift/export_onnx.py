"""ACT checkpoint -> ONNX graph (images + state -> action chunk) and norm.json for numpy pre/post.

  python -m viewshift.export_onnx --ckpt <checkpoint>/pretrained_model --out <dir> [--opset 18]

The graph takes normalised inputs and returns normalised actions; numpy_pre/numpy_post do what
the checkpoint's LeRobot pre/post-processors do, so the Pi needs only numpy and onnxruntime.
The VAE encoder is not part of the graph: at inference ACT feeds a zero latent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from viewshift.onnx_io import numpy_post, numpy_pre, session

__all__ = ["ActInference", "export", "numpy_post", "numpy_pre", "parity"]


def _norm_entry(step, key: str) -> dict:
    from lerobot.configs.types import NormalizationMode

    mode = step.norm_map.get(step.features[key].type, NormalizationMode.IDENTITY)
    stats = step._tensor_stats.get(key)
    if mode == NormalizationMode.IDENTITY or stats is None:
        return {"mode": "IDENTITY"}
    names = {NormalizationMode.MEAN_STD: ("mean", "std"),
             NormalizationMode.MIN_MAX: ("min", "max")}.get(mode)
    if names is None:
        raise ValueError(f"{key}: normalisation {mode} not supported by the numpy path")
    return {"mode": mode.value, **{n: stats[n].double().cpu().numpy().tolist() for n in names}}


def norm_from_processors(pre, post, cameras: list[str]) -> dict:
    from lerobot.processor.normalize_processor import (
        NormalizerProcessorStep,
        UnnormalizerProcessorStep,
    )

    (n,) = [s for s in pre.steps if isinstance(s, NormalizerProcessorStep)]
    (u,) = [s for s in post.steps if isinstance(s, UnnormalizerProcessorStep)]
    if n.eps != u.eps:
        raise ValueError("pre and post processors use different eps")
    inputs = {c: _norm_entry(n, f"observation.images.{c}") for c in cameras}
    inputs["state"] = _norm_entry(n, "observation.state")
    return {"eps": n.eps, "cameras": cameras, "inputs": inputs, "action": _norm_entry(u, "action")}


class ActInference(torch.nn.Module):
    """policy.model with positional inputs: one image per camera, then the state (all normalised)."""

    def __init__(self, policy):
        super().__init__()
        self.model = policy.model
        self.n_cameras = len(policy.config.image_features)
        self.eval()

    def forward(self, *x):
        from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

        batch = {OBS_IMAGES: list(x[: self.n_cameras]), OBS_STATE: x[self.n_cameras]}
        return self.model(batch)[0]


def _load(ckpt: Path):
    from viewshift.evaluate import torch_policy_fn

    fn = torch_policy_fn(Path(ckpt), device="cpu")
    if fn.policy.config.type != "act":
        raise ValueError(f"only ACT is exported, not {fn.policy.config.type}")
    return fn


def export(ckpt: Path, out_dir: Path, opset: int = 18) -> None:
    fn = _load(ckpt)
    cfg = fn.policy.config
    norm = norm_from_processors(fn.pre, fn.post, fn.cameras)
    norm.update(state_dim=cfg.robot_state_feature.shape[0], chunk_size=cfg.chunk_size,
                n_action_steps=cfg.n_action_steps, opset=opset)
    model = ActInference(fn.policy)
    h, w = cfg.image_features[f"observation.images.{fn.cameras[0]}"].shape[1:]
    args = tuple(torch.zeros(1, 3, h, w) for _ in fn.cameras) + (torch.zeros(1, norm["state_dim"]),)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, args, str(out_dir / "policy.onnx"), dynamo=False,
                      input_names=[*fn.cameras, "state"], output_names=["actions"],
                      opset_version=opset)
    (out_dir / "norm.json").write_text(json.dumps(norm, indent=1) + "\n")


def parity(ckpt: Path, out_dir: Path, n: int = 32, seed: int = 0) -> float:
    """Max abs difference of normalised actions, PyTorch vs ONNX Runtime, on n random inputs."""
    fn = _load(ckpt)
    model = ActInference(fn.policy)
    norm = json.loads((Path(out_dir) / "norm.json").read_text())
    sess = session(out_dir)
    rng, worst = np.random.default_rng(seed), 0.0
    for _ in range(n):
        obs = {c: rng.integers(0, 256, (128, 128, 3), dtype=np.uint8) for c in norm["cameras"]}
        obs.update(state=rng.normal(size=8).astype(np.float32), task_id=int(rng.integers(10)))
        x = numpy_pre(obs, norm)
        with torch.inference_mode():
            want = model(*(torch.from_numpy(x[k]) for k in [*norm["cameras"], "state"])).numpy()
        got = sess.run(["actions"], x)[0]
        worst = max(worst, float(np.abs(got - want).max()))
    return worst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--n", type=int, default=32)
    a = ap.parse_args()
    export(a.ckpt, a.out, a.opset)
    print(json.dumps({"opset": a.opset, "parity_max_abs": parity(a.ckpt, a.out, a.n), "n": a.n}))


if __name__ == "__main__":
    main()
