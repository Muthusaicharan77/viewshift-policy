"""How episodes fail on the training view: which bowl is lifted, how close the gripper gets, where
the bowl ends up. Uses init states 10-19, so the gate episodes (0-9) are not used for choices.

  python -m viewshift.diagnose --ckpt <dir> --n-action-steps 50 25 10 --shard 0/4 --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


class Watch:
    """The policy, plus measurements of the scene before each action."""

    def __init__(self, policy_fn, env):
        self.fn, self.env = policy_fn, env

    def reset(self, seed: int) -> None:
        self.fn.reset(seed)
        self.start, self.rise, self.near = None, [0.0, 0.0], [np.inf, np.inf]

    def __call__(self, obs: dict) -> np.ndarray:
        self.look()
        return self.fn(obs)

    def look(self) -> None:
        from viewshift.render import observe

        o = observe(self.env)
        bowls = [np.asarray(o[f"akita_black_bowl_{k}_pos"]) for k in (1, 2)]
        if self.start is None:
            self.start = [float(b[2]) for b in bowls]
        hand = np.asarray(o["robot0_eef_pos"])
        for k, b in enumerate(bowls):
            self.rise[k] = max(self.rise[k], float(b[2]) - self.start[k])
            self.near[k] = min(self.near[k], float(np.linalg.norm(hand - b)))
        self.to_plate = [float(np.linalg.norm((b - o["plate_1_pos"])[:2])) for b in bowls]

    def result(self) -> dict:
        self.look()
        return {f"{who}_{what}": round(v[k], 4)
                for k, who in enumerate(("target", "other"))
                for what, v in (("rise", self.rise), ("near", self.near), ("to_plate", self.to_plate))}


def contact_sheet(frames: list, path: Path, n: int = 10) -> None:
    from PIL import Image

    pick = np.linspace(0, len(frames) - 1, n).astype(int)
    Image.fromarray(np.concatenate([frames[i] for i in pick], axis=1)).save(path)


def main() -> None:
    from viewshift.gl import setup_gpu_egl

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--n-action-steps", type=int, nargs="+", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    setup_gpu_egl()
    from viewshift.camera import V
    from viewshift.evaluate import plan, run_episode, torch_policy_fn
    from viewshift.libero_io import get_init_states, make_env, task_language
    from viewshift.render import base_camera

    suite, (i, n) = "libero_spatial", map(int, a.shard.split("/"))
    a.out.mkdir(parents=True, exist_ok=True)
    fn = torch_policy_fn(a.ckpt)
    env, current = None, None
    with open(a.out / f"diagnose.{i}.jsonl", "w") as f:
        for view, task, init in plan([V(0, 0)], range(10), range(10, 20), (i, n)):
            if task != current:
                if env is not None:
                    env.close()
                env, current = make_env(suite, task), task
                env.reset()
                base, inits = base_camera(env), get_init_states(suite, task)
            watch = Watch(fn, env)
            for k in a.n_action_steps:
                fn.policy.config.n_action_steps = k
                r = run_episode(env, watch, view, base, inits[init], 240,
                                task=task_language(suite, task), task_id=task, record_frames=True)
                frames = r.pop("frames")
                f.write(json.dumps({"n_action_steps": k, "task_id": task, "init_id": init, **r,
                                    **watch.result()}) + "\n")
                f.flush()
                if k == a.n_action_steps[0] and not r["success"]:
                    contact_sheet(frames, a.out / f"fail_t{task}_i{init}.png")
    env.close()


if __name__ == "__main__":
    main()
