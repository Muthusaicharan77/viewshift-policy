"""Kaggle smoke test: versions, rendering, LIBERO facts and timings -> env.json.

Usage: python -m viewshift.smoke --out /kaggle/working/00_smoke [--data /tmp/libero]
Every measurement is wrapped so one failure is recorded instead of aborting the run.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import numpy as np

from viewshift.gl import assert_gpu_renderer, setup_gpu_egl
from viewshift.libero_io import demo_files, download_demos, horizon_from_lengths, make_env

SUITE = "libero_spatial"


def _try(report: dict, key: str, fn):
    try:
        report.update(fn())
    except Exception as e:  # noqa: BLE001 - recorded, not raised: the smoke test must finish
        report[f"{key}_error"] = f"{type(e).__name__}: {e}"
        report[f"{key}_traceback"] = traceback.format_exc()[-2000:]


def versions() -> dict:
    import torch

    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    return {
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(), "gpu": gpu,
        "lerobot": version("lerobot"), "mujoco": version("mujoco"),
        "robosuite": version("robosuite"), "hf_libero": version("hf-libero"),
    }


def render_check() -> dict:
    env = make_env(SUITE, 0)
    obs = env.reset()
    img = obs["agentview_image"]
    out = {
        "gl_renderer": assert_gpu_renderer(),
        "render_shape": list(img.shape), "render_std": float(img.std()),
        "obs_keys": sorted(obs.keys()),
        "control_freq": float(env.env.control_freq),
    }
    t = time.perf_counter()
    for _ in range(500):
        env.step(np.zeros(7))
    out["env_steps_per_s"] = 500 / (time.perf_counter() - t)
    env.close()
    return out


def demo_facts(data: Path) -> dict:
    import h5py

    download_demos(SUITE, data)
    lengths, keys = [], None
    for f in demo_files(SUITE, data):
        with h5py.File(f, "r") as h:
            for d in h["data"]:
                lengths.append(int(h["data"][d]["actions"].shape[0]))
                if keys is None:
                    keys = {
                        "demo_keys": sorted(h["data"][d].keys()),
                        "obs_keys": sorted(h["data"][d]["obs"].keys()) if "obs" in h["data"][d] else [],
                        "attrs": sorted(h["data"][d].attrs.keys()),
                        "data_attrs": sorted(h["data"].attrs.keys()),
                    }
    return {
        "n_demos": len(lengths), "demo_len_min": min(lengths),
        "demo_len_median": float(np.median(lengths)), "demo_len_max": max(lengths),
        "horizon": horizon_from_lengths(lengths), "hdf5_layout": keys,
    }


def render_speed(data: Path) -> dict:
    import h5py

    env = make_env(SUITE, 0)
    env.reset()
    f = demo_files(SUITE, data)[0]
    with h5py.File(f, "r") as h:
        states = h["data/demo_0/states"][()]
    sim = env.env.sim
    t = time.perf_counter()
    n = 0
    for s in states[:100]:
        sim.set_state_from_flattened(s)
        sim.forward()
        for _ in range(5):
            sim.render(camera_name="agentview", width=128, height=128)
            n += 1
    env.close()
    return {"render_frames_per_s": n / (time.perf_counter() - t)}


def train_speed() -> dict:
    import torch
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    feats_in = {
        "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 128, 128)),
        "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 128, 128)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
    }
    feats_out = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    out = {}
    for name, cfg, pol, n_obs, horizon in [
        ("act", ACTConfig(input_features=feats_in, output_features=feats_out,
                          chunk_size=50, n_action_steps=50), ACTPolicy, 1, 50),
        ("dp", DiffusionConfig(input_features=feats_in, output_features=feats_out,
                               noise_scheduler_type="DDIM", num_inference_steps=10), DiffusionPolicy, 2, 64),
    ]:
        try:
            policy = pol(cfg).to(dev).train()
            opt = torch.optim.AdamW(policy.parameters(), lr=1e-5)
            b = 32
            shape_t = (b, n_obs) if name == "dp" else (b,)
            batch = {
                "observation.images.front": torch.rand(*shape_t, 3, 128, 128, device=dev),
                "observation.images.wrist": torch.rand(*shape_t, 3, 128, 128, device=dev),
                "observation.state": torch.randn(*shape_t, 8, device=dev),
                "action": torch.randn(b, horizon, 7, device=dev),
                "action_is_pad": torch.zeros(b, horizon, dtype=torch.bool, device=dev),
            }
            out[f"{name}_params_m"] = sum(p.numel() for p in policy.parameters()) / 1e6
            for i in range(220):
                if i == 20:
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    t = time.perf_counter()
                loss, _ = policy.forward(batch)
                opt.zero_grad()
                loss.backward()
                opt.step()
            if dev == "cuda":
                torch.cuda.synchronize()
            out[f"{name}_it_per_s_b32"] = 200 / (time.perf_counter() - t)
        except Exception as e:  # noqa: BLE001 - recorded in env.json
            out[f"{name}_error"] = f"{type(e).__name__}: {e}"
            out[f"{name}_traceback"] = traceback.format_exc()[-2000:]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("/tmp/libero"))
    a = ap.parse_args()
    setup_gpu_egl()
    a.out.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    for key, fn in [
        ("versions", versions),
        ("render", render_check),
        ("demos", lambda: demo_facts(a.data)),
        ("render_speed", lambda: render_speed(a.data)),
        ("train", train_speed),
    ]:
        _try(report, key, fn)
        (a.out / "env.json").write_text(json.dumps(report, indent=2, default=str))
        print(key, "done", flush=True)
    print(json.dumps({k: v for k, v in report.items() if "traceback" not in k}, indent=2, default=str))


if __name__ == "__main__":
    main()
