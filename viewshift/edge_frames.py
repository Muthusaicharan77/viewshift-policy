"""Frames for INT8 calibration and for the quantisation error, taken from a rendered training set.

  python -m viewshift.edge_frames --data <dir>/libero_spatial_TRAIN5 --out frames.npz

Run where the dataset is (Kaggle): the images are stored as video. Calibration frames come from
demos 0-44, error frames from demos 45-49, so the two sets share no demonstration. The npz holds
what evaluate.policy_obs gives a policy: HWC uint8 images, the 8 robot state values, the task id.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

HELD_DEMOS = range(45, 50)


def read_rows(root: Path) -> list[dict]:
    with open(Path(root) / "episode_index.csv", newline="") as f:
        return [{"episode": int(r["episode_index"]), "demo": int(r["demo_key"].split("_")[-1]),
                 "task_id": int(r["task_id"]), "view": r["view_name"], "length": int(r["length"])}
                for r in csv.DictReader(f)]


def split_frames(rows: list[dict], n_calib: int, n_held: int, seed: int = 0
                 ) -> dict[str, list[tuple[int, int, int]]]:
    """(global index, episode, frame) per set, drawn uniformly over the frames of each set."""
    start, frames = 0, {"calib": [], "held": []}
    for r in sorted(rows, key=lambda r: r["episode"]):
        part = "held" if r["demo"] in HELD_DEMOS else "calib"
        frames[part] += [(start + t, r["episode"], t) for t in range(r["length"])]
        start += r["length"]
    rng = np.random.default_rng(seed)
    out = {}
    for part, n in (("calib", n_calib), ("held", n_held)):
        idx = rng.choice(len(frames[part]), size=n, replace=False)
        out[part] = [frames[part][i] for i in sorted(idx)]
    return out


def _to_uint8_hwc(x) -> np.ndarray:
    a = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    return np.clip(np.rint(a.transpose(1, 2, 0) * 255), 0, 255).astype(np.uint8)


def dump(root: Path, out: Path, n_calib: int = 256, n_held: int = 512, seed: int = 0) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(root)
    rows = read_rows(root)
    task_of = {r["episode"]: r["task_id"] for r in rows}
    ds = LeRobotDataset(repo_id=f"local/{root.name}", root=root)
    arrays = {}
    for part, picks in split_frames(rows, n_calib, n_held, seed).items():
        cols = {"front": [], "wrist": [], "state": [], "task_id": [], "episode": [], "frame": []}
        for g, ep, t in picks:
            item = ds[g]
            if int(item["episode_index"]) != ep or int(item["frame_index"]) != t:
                raise ValueError(f"index {g}: expected episode {ep} frame {t}")
            cols["front"].append(_to_uint8_hwc(item["observation.images.front"]))
            cols["wrist"].append(_to_uint8_hwc(item["observation.images.wrist"]))
            cols["state"].append(np.asarray(item["observation.state"], np.float32)[:8])
            cols["task_id"].append(task_of[ep])
            cols["episode"].append(ep)
            cols["frame"].append(t)
        arrays.update({f"{part}_{k}": np.stack(v) for k, v in cols.items()})
    np.savez_compressed(out, **arrays)


def load(path: Path, part: str) -> list[dict]:
    """The frames of one set as policy observations."""
    z = np.load(path)
    return [{"front": z[f"{part}_front"][i], "wrist": z[f"{part}_wrist"][i],
             "state": z[f"{part}_state"][i], "task_id": int(z[f"{part}_task_id"][i])}
            for i in range(len(z[f"{part}_task_id"]))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--calib", type=int, default=256)
    ap.add_argument("--held", type=int, default=512)
    a = ap.parse_args()
    dump(a.data, a.out, a.calib, a.held)


if __name__ == "__main__":
    main()
