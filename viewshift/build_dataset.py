"""Render LIBERO demos from several viewpoints into one LeRobot dataset (one episode per view).

Usage (Kaggle GPU):
  python -m viewshift.build_dataset --suite libero_spatial --views TRAIN3 \
      --demos /tmp/libero --out /kaggle/working/libero_spatial_TRAIN3
  python -m viewshift.build_dataset --demos /tmp/libero --out preview.png --preview
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

from viewshift.camera import TEST12, VIEW_SETS, ViewSpec

_IMG = {"dtype": "video", "shape": (128, 128, 3), "names": ["height", "width", "channels"]}
FEATURES: dict = {
    "observation.images.front": dict(_IMG),
    "observation.images.wrist": dict(_IMG),
    "observation.state": {"dtype": "float32", "shape": (8,), "names": None},
    "action": {"dtype": "float32", "shape": (7,), "names": None},
}


@dataclass(frozen=True)
class EpisodeRow:
    demo_key: str
    task_id: int
    view_name: str
    length: int


def plan_episodes(demos: list[tuple[str, int, int]], views: list[ViewSpec]) -> list[EpisodeRow]:
    """(demo_key, task_id, length) per demo -> one row per demo x view, demo-major order."""
    return [EpisodeRow(k, t, v.name, n) for k, t, n in demos for v in views]


def check_chunk_fits(min_len: int, chunk_size: int) -> None:
    if chunk_size > min_len:
        raise ValueError(f"action chunk {chunk_size} is longer than the shortest demo ({min_len})")


def _demo_index(key: str) -> int:
    return int(key.rsplit("_", 1)[1])


def demo_lengths(h5_path: Path) -> list[tuple[str, int]]:
    """(demo_key, n_frames) in numeric demo order."""
    import h5py

    with h5py.File(h5_path, "r") as h:
        keys = sorted(h["data"].keys(), key=_demo_index)
        return [(k, int(h["data"][k]["actions"].shape[0])) for k in keys]


def _parse_tasks(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def write_episodes(ds, ep: dict, views: list[ViewSpec], task: str) -> None:
    """One LeRobot episode per view from a rerender_demo() result (same state, action, wrist)."""
    for v in views:
        for t in range(len(ep["action"])):
            ds.add_frame({
                "observation.images.front": ep[f"front:{v.name}"][t],
                "observation.images.wrist": ep["wrist"][t],
                "observation.state": ep["state"][t],
                "action": ep["action"][t],
                "task": task,
            })
        ds.save_episode()


def build(suite: str, views_name: str, demos_root: Path, out: Path, tasks: list[int],
          fps: int) -> dict:
    import h5py
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from viewshift.libero_io import demo_files, make_env, task_language
    from viewshift.render import rerender_demo

    views = VIEW_SETS[views_name]
    files = demo_files(suite, demos_root)
    ds = LeRobotDataset.create(repo_id=f"local/{suite}_{views_name}", fps=fps, root=out,
                               features=FEATURES, use_videos=True)
    rows: list[EpisodeRow] = []
    t0 = time.perf_counter()
    for task_id in tasks:
        lang = task_language(suite, task_id)
        env = make_env(suite, task_id)
        env.reset()
        lengths = demo_lengths(files[task_id])
        check_chunk_fits(min(n for _, n in lengths), 50)
        with h5py.File(files[task_id], "r") as h:
            for demo_key, _ in lengths:
                ep = rerender_demo(env, h, demo_key, views, task=lang)
                write_episodes(ds, ep, views, lang)
                rows += [EpisodeRow(demo_key, task_id, v.name, len(ep["action"])) for v in views]
        env.close()
        print(f"task {task_id} done: {len(rows)} episodes, {time.perf_counter() - t0:.0f} s",
              flush=True)
    ds.finalize()
    with open(out / "episode_index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode_index", "demo_key", "task_id", "view_name", "length"])
        for i, r in enumerate(rows):
            w.writerow([i, r.demo_key, r.task_id, r.view_name, r.length])
    return {"episodes": len(rows), "frames": sum(r.length for r in rows),
            "wall_s": time.perf_counter() - t0}


def preview(suite: str, demos_root: Path, out_png: Path) -> None:
    import h5py

    from viewshift.libero_io import demo_files, make_env
    from viewshift.render import preview_grid

    env = make_env(suite, 0)
    env.reset()
    with h5py.File(demo_files(suite, demos_root)[0], "r") as h:
        preview_grid(env, h, "demo_0", TEST12, out_png)
    env.close()


def main() -> None:
    from viewshift.gl import setup_gpu_egl

    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--views", choices=sorted(VIEW_SETS), default="TRAIN1")
    ap.add_argument("--demos", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--fps", type=int, default=20, help="control_freq from results/00_smoke")
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    setup_gpu_egl()
    from viewshift.libero_io import download_demos

    download_demos(a.suite, a.demos)
    if a.preview:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        preview(a.suite, a.demos, a.out)
        print("preview written:", a.out)
        return
    stats = build(a.suite, a.views, a.demos, a.out, _parse_tasks(a.tasks), a.fps)
    print(json.dumps(stats))
    (a.out / "build_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
