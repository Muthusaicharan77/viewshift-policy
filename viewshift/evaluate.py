"""Closed-loop evaluation of one checkpoint over views x tasks x init states -> episodes.jsonl.

  python -m viewshift.evaluate --ckpt <pretrained_model dir> --arm A1 --views TEST12 \
      --out results/30_eval_A1/episodes.jsonl [--shard 0/4]

Episodes already in the file are skipped. Each episode is seeded on its own, so neither the shard
count nor a resume changes a result. Shards must write to different files.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from viewshift.camera import VIEW_SETS, ViewSpec
from viewshift.images import to_policy_image
from viewshift.libero_io import obs_to_state
from viewshift.task_input import STATE_DIM, one_hot

SETTLE_ACTION = np.array([0, 0, 0, 0, 0, 0, -1.0])


def load_episodes(path: Path) -> list[dict]:
    """All episodes; a last line cut off by an interrupted run is removed from the file."""
    if not Path(path).exists():
        return []
    text = Path(path).read_text()
    whole = text[: text.rfind("\n") + 1]
    if whole != text:
        Path(path).write_text(whole)
    return [json.loads(line) for line in whole.splitlines() if line]


def done_keys(path: Path) -> set[tuple]:
    return {(e["view"], e["task_id"], e["init_id"], e["seed"]) for e in load_episodes(path)}


def plan(views: list[ViewSpec], tasks: Iterable[int], inits: Iterable[int],
         shard: tuple[int, int] = (0, 1)) -> list[tuple[ViewSpec, int, int]]:
    """Episodes grouped by task (one env per task), every n-th one for shard (i, n)."""
    inits = list(inits)
    eps = [(v, t, i) for t in tasks for v in views for i in inits]
    return eps[shard[0] :: shard[1]]


def policy_obs(env, task: str, task_id: int) -> dict:
    """What the policy sees now, through the same calls that rendered the training data."""
    from viewshift.render import FRONT_KEY, WRIST_KEY, observe

    o = observe(env)
    return {"front": to_policy_image(o[FRONT_KEY]), "wrist": to_policy_image(o[WRIST_KEY]),
            "state": obs_to_state(o), "task": task, "task_id": task_id}


def run_episode(env, policy_fn, view: ViewSpec, base, init_state, horizon: int,
                settle_steps: int = 10, seed: int = 0, task: str = "",
                record_frames: bool = False, *, task_id: int) -> dict:
    """base: base_camera(env) taken once, before any view was applied."""
    from viewshift.render import apply_view

    env.seed(seed)
    env.reset()
    env.set_init_state(init_state)
    apply_view(env, view, base)
    for _ in range(settle_steps):
        env.step(SETTLE_ACTION)
    policy_fn.reset(seed)
    success, steps, frames = False, 0, []
    while steps < horizon and not success:
        obs = policy_obs(env, task, task_id)
        if record_frames:
            frames.append(obs["front"])
        _, _, done, _ = env.step(np.asarray(policy_fn(obs), dtype=np.float64))
        success, steps = bool(done), steps + 1
    out = {"success": success, "steps": steps}
    if record_frames:
        out["frames"] = frames
    return out


class torch_policy_fn:  # used like a function: fn(obs) -> action (7,)
    """A LeRobot checkpoint with its saved normalisation, as in lerobot_eval.py v0.7.1."""

    def __init__(self, ckpt: Path, device: str | None = None, n_action_steps: int | None = None):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg = PreTrainedConfig.from_pretrained(ckpt)
        cfg.device = self.device
        if n_action_steps is not None:  # replan more often than the checkpoint was saved with
            cfg.n_action_steps = n_action_steps
        self.n_action_steps = cfg.n_action_steps
        self.policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg)
        self.policy.to(self.device).eval()
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=str(ckpt),
            preprocessor_overrides={"device_processor": {"device": self.device}})
        # Checkpoints from before 2026-12-25 have no task input (8 state values).
        self.task_input = cfg.robot_state_feature.shape[0] == STATE_DIM
        self.cameras = [k.rsplit(".", 1)[1] for k in cfg.image_features]

    def reset(self, seed: int) -> None:
        import torch

        torch.manual_seed(seed)  # diffusion sampling noise
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def __call__(self, obs: dict) -> np.ndarray:
        import torch

        batch = {f"observation.images.{c}":
                 torch.from_numpy(obs[c]).permute(2, 0, 1)[None].float() / 255
                 for c in self.cameras}
        state = obs["state"]
        if self.task_input:
            state = np.concatenate([state, one_hot(obs["task_id"])])
        batch["observation.state"] = torch.from_numpy(state)[None]
        batch["task"] = [obs["task"]]
        with torch.inference_mode():
            action = self.post(self.policy.select_action(self.pre(batch)))
        return action[0].float().cpu().numpy()


class onnx_policy_fn:
    """An exported policy (viewshift.export_onnx) run with onnxruntime and numpy only."""

    def __init__(self, out_dir: Path, n_action_steps: int | None = None, threads: int | None = None):
        from viewshift.onnx_io import session

        self.norm = json.loads((Path(out_dir) / "norm.json").read_text())
        self.n_action_steps = n_action_steps or self.norm["n_action_steps"]
        if not 1 <= self.n_action_steps <= self.norm["chunk_size"]:
            raise ValueError(f"n_action_steps {self.n_action_steps} outside 1..chunk_size")
        self.sess = session(out_dir, threads)
        self.queue: list[np.ndarray] = []

    def reset(self, seed: int) -> None:
        self.queue = []

    def __call__(self, obs: dict) -> np.ndarray:
        from viewshift.onnx_io import numpy_post, numpy_pre

        if not self.queue:
            chunk = self.sess.run(["actions"], numpy_pre(obs, self.norm))[0][0]
            self.queue = list(numpy_post(chunk[: self.n_action_steps], self.norm))
        return self.queue.pop(0)


def evaluate(policy_fn: Callable, arm: str, suite: str, episodes: list, seed: int, horizon: int,
             out: Path) -> None:
    from viewshift.libero_io import get_init_states, make_env, task_language
    from viewshift.render import base_camera

    skip = done_keys(out)
    todo = [e for e in episodes if (e[0].name, e[1], e[2], seed) not in skip]
    print(f"{len(todo)} episodes to run, {len(episodes) - len(todo)} already done", flush=True)
    env, current, t0 = None, None, time.perf_counter()
    with open(out, "a") as f:
        for n, (view, task_id, init_id) in enumerate(todo, 1):
            if task_id != current:
                if env is not None:
                    env.close()
                env, current = make_env(suite, task_id), task_id
                env.reset()
                if n == 1:
                    from viewshift.gl import assert_gpu_renderer

                    print("renderer:", assert_gpu_renderer(), flush=True)
                base, inits = base_camera(env), get_init_states(suite, task_id)
                lang = task_language(suite, task_id)
            r = run_episode(env, policy_fn, view, base, inits[init_id], horizon, seed=seed,
                            task=lang, task_id=task_id)
            f.write(json.dumps({
                "arm": arm, "view": view.name, "d_az": view.d_azimuth_deg,
                "d_el": view.d_elevation_deg, "task_id": task_id, "init_id": init_id,
                "seed": seed, "n_action_steps": getattr(policy_fn, "n_action_steps", None),
                **r}) + "\n")
            f.flush()
            if n % 25 == 0:
                print(f"{n}/{len(todo)}, {(time.perf_counter() - t0) / n:.1f} s/episode",
                      flush=True)
    if env is not None:
        env.close()


def main() -> None:
    from viewshift.build_dataset import _parse_tasks as parse_range
    from viewshift.camera import V
    from viewshift.gl import setup_gpu_egl

    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt", type=Path, help="LeRobot checkpoint (pretrained_model)")
    src.add_argument("--onnx", type=Path, help="exported policy dir (policy.onnx + norm.json)")
    ap.add_argument("--threads", type=int, default=1, help="onnxruntime threads per process")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--views", default="TEST12", help="a view set, or 'az,el;az,el;...'")
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--inits", default="0-9")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=240, help="from results/00_smoke/env.json")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th episode")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-action-steps", type=int, default=None,
                    help="moves run before replanning; default: the checkpoint's own setting")
    a = ap.parse_args()
    setup_gpu_egl()
    views = VIEW_SETS.get(a.views) or [V(*map(int, p.split(","))) for p in a.views.split(";")]
    i, n = map(int, a.shard.split("/"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fn = (onnx_policy_fn(a.onnx, n_action_steps=a.n_action_steps, threads=a.threads) if a.onnx
          else torch_policy_fn(a.ckpt, n_action_steps=a.n_action_steps))
    evaluate(fn, a.arm, a.suite,
             plan(views, parse_range(a.tasks), parse_range(a.inits), (i, n)),
             a.seed, a.horizon, a.out)


if __name__ == "__main__":
    main()
