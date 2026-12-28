"""Train one arm with lerobot-train.

Usage: python -m viewshift.train --arm A1 --data <dir with libero_spatial_TRAIN*> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from viewshift.arms import ARMS, Arm
from viewshift.task_input import STATE_DIM, state_dim

STEPS, BATCH = 60_000, 32
ALL_CAMERAS = ("front", "wrist")


def _jitter(kind: str, name: str, lo: float, hi: float) -> dict:
    return {"weight": 1.0, "type": kind, "kwargs": {name: [lo, hi]}}


# LeRobot 0.7.1's default set with a stronger affine. The CLI replaces the whole dict, so every
# transform is listed.
AUGMENT_TFS = {
    "brightness": _jitter("ColorJitter", "brightness", 0.8, 1.2),
    "contrast": _jitter("ColorJitter", "contrast", 0.8, 1.2),
    "saturation": _jitter("ColorJitter", "saturation", 0.5, 1.5),
    "hue": _jitter("ColorJitter", "hue", -0.05, 0.05),
    "sharpness": _jitter("SharpnessJitter", "sharpness", 0.5, 1.5),
    "affine": {"weight": 1.0, "type": "RandomAffine",
               "kwargs": {"degrees": [-15.0, 15.0], "translate": [0.1, 0.1]}},
}


def dataset_dir(data: Path, arm: Arm) -> Path:
    return data / f"libero_spatial_{arm.dataset}"


def build_train_cmd(arm: Arm, data_root: Path, out: Path, steps: int, batch: int,
                    resume: bool = False) -> list[str]:
    """lerobot-train argv. data_root is the arm's own dataset directory."""
    cmd = ["lerobot-train"]
    if resume:  # everything else comes from the checkpoint; these flags override it
        cfg = out / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
        cmd += [f"--config_path={cfg}", "--resume=true"]
    cmd += [
        f"--dataset.repo_id=local/{data_root.name}",
        f"--dataset.root={data_root}",
        f"--output_dir={out}",
        f"--steps={steps}",
        f"--batch_size={batch}",
        "--save_freq=10000",
        "--seed=1000",
    ]
    if resume:
        return cmd
    cmd += [f"--policy.type={arm.policy}", "--policy.push_to_hub=false",
            "--trackio.enable=false"]
    cmd += [f"--policy.{k}={v}" for k, v in arm.overrides.items()]
    if arm.cameras != ALL_CAMERAS:
        # Left unset, LeRobot takes every feature of the dataset as input.
        feats = {f"observation.images.{c}": {"type": "VISUAL", "shape": [3, 128, 128]}
                 for c in arm.cameras}
        feats["observation.state"] = {"type": "STATE", "shape": [STATE_DIM]}
        cmd.append(f"--policy.input_features={json.dumps(feats)}")
    if arm.augment:
        cmd += ["--dataset.image_transforms.enable=true",
                f"--dataset.image_transforms.tfs={json.dumps(AUGMENT_TFS)}"]
    return cmd


def run_until_checkpoint(cmd: list[str], out: Path, step: int, poll: float = 30.0) -> None:
    """Run training and stop it once checkpoints/last points at `step`.

    For runs longer than one Kaggle session: the command keeps the full --steps, so the learning
    rate schedule is the one of the whole run, and a later --resume run continues from here.
    LeRobot moves `last` only after the checkpoint is written."""
    name = f"{step:06d}"
    last = out / "checkpoints" / "last"
    proc = subprocess.Popen(cmd)
    try:
        while True:
            if last.is_symlink() and last.resolve().name == name:
                proc.terminate()
                proc.wait(timeout=120)
                print(f"stopped at checkpoint {name}", flush=True)
                return
            code = proc.poll()
            if code is not None:
                if code:
                    raise RuntimeError(f"training exited with code {code}")
                raise RuntimeError(f"training ended without checkpoint {name}")
            time.sleep(poll)
    finally:
        if proc.poll() is None:
            proc.kill()


def run_with_encoder(cmd: list[str], encoder: Path) -> None:
    """lerobot-train in this process, with the encoder loaded right after LeRobot builds the
    policy. Seeds, data order and every other weight stay as in the arm without it."""
    import sys

    from lerobot.scripts import lerobot_train as lt

    from viewshift import backbone

    build = lt.make_policy

    def make_policy(*args, **kwargs):
        policy = build(*args, **kwargs)
        print(f"encoder: {backbone.load_encoder(policy, encoder)} tensors from {encoder}", flush=True)
        return policy

    lt.make_policy = make_policy
    sys.argv = cmd
    lt.main()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--encoder", type=Path)
    ap.add_argument("--stop-at", type=int, help="stop once the checkpoint of this step is saved")
    ap.add_argument("--extra", action="append", default=[],
                    help="further lerobot-train flag, e.g. --extra=--save_freq=500 (smoke runs)")
    a = ap.parse_args(argv)
    arm = ARMS[a.arm]
    if bool(a.encoder) != bool(arm.pretrained_encoder):
        ap.error(f"{arm.name} is defined with pretrained_encoder={arm.pretrained_encoder}")
    if state_dim(dataset_dir(a.data, arm)) != STATE_DIM:
        ap.error(f"{dataset_dir(a.data, arm)} has no task input; run python -m viewshift.task_input")
    cmd = build_train_cmd(arm, dataset_dir(a.data, arm), a.out, a.steps, a.batch, a.resume)
    cmd += a.extra
    print(" ".join(cmd), flush=True)
    if a.stop_at and a.encoder and not a.resume:
        ap.error("--stop-at is not supported together with --encoder")
    if a.encoder and not a.resume:  # a resumed run takes all weights from its checkpoint
        run_with_encoder(cmd, a.encoder)
    elif a.stop_at:
        run_until_checkpoint(cmd, a.out, a.stop_at)
    else:
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
