import json
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from viewshift.arms import ARMS, Arm
from viewshift.train import build_train_cmd, dataset_dir, main

ROOT = Path(__file__).resolve().parent.parent


def _parse(cmd):
    """The argv as lerobot-train itself would read it."""
    import draccus
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.act.configuration_act import ACTConfig  # noqa: F401 (registers "act")
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig  # noqa: F401

    assert cmd[0] == "lerobot-train"
    return draccus.parse(TrainPipelineConfig, args=cmd[1:])


def test_cmd_a1():
    cmd = build_train_cmd(ARMS["A1"], Path("/d/TRAIN1"), Path("/o/A1"), steps=60000, batch=32)
    for flag in ["--policy.type=act", "--dataset.root=/d/TRAIN1", "--steps=60000",
                 "--batch_size=32", "--save_freq=10000", "--seed=1000",
                 "--policy.chunk_size=50", "--policy.n_action_steps=10", "--output_dir=/o/A1"]:
        assert flag in cmd
    assert not any("image_transforms" in f for f in cmd)


def test_equal_compute():
    acts = [a for a in ARMS.values() if a.policy == "act"]
    assert len(acts) == 6
    cmds = [build_train_cmd(a, Path("/d"), Path("/o"), 60000, 32) for a in acts]
    assert all("--steps=60000" in c and "--batch_size=32" in c for c in cmds)


def test_dp_overrides():
    c = build_train_cmd(ARMS["D1"], Path("/d"), Path("/o"), 60000, 32)
    assert "--policy.noise_scheduler_type=DDIM" in c and "--policy.num_inference_steps=10" in c


def test_every_arm_replans_every_10_moves():
    """One replanning setting for all arms (docs/decisions.md, 2026-12-26)."""
    for arm in ARMS.values():
        assert arm.overrides["n_action_steps"] == 10, arm.name


def test_resume_flag():
    c = build_train_cmd(ARMS["A1"], Path("/d"), Path("/o"), 60000, 32, resume=True)
    assert "--resume=true" in c
    assert "--config_path=/o/checkpoints/last/pretrained_model/train_config.json" in c


@pytest.mark.parametrize("name", list(ARMS))
def test_lerobot_parses_every_arm(name):
    arm = ARMS[name]
    cfg = _parse(build_train_cmd(arm, Path("/d"), Path("/o"), 60000, 32))
    assert cfg.policy.type == arm.policy
    assert cfg.policy.push_to_hub is False
    assert cfg.trackio.enable is False
    assert (cfg.steps, cfg.batch_size, cfg.seed) == (60000, 32, 1000)
    assert cfg.dataset.image_transforms.enable is arm.augment


def test_augment_affine_reaches_the_transform():
    import torch
    from lerobot.transforms import ImageTransforms

    cfg = _parse(build_train_cmd(ARMS["A2"], Path("/d"), Path("/o"), 60000, 32))
    tf = cfg.dataset.image_transforms
    assert list(tf.tfs["affine"].kwargs["degrees"]) == [-15.0, 15.0]
    assert list(tf.tfs["affine"].kwargs["translate"]) == [0.1, 0.1]
    assert set(tf.tfs) == {"brightness", "contrast", "saturation", "hue", "sharpness", "affine"}
    assert ImageTransforms(tf)(torch.rand(3, 128, 128)).shape == (3, 128, 128)


def test_front_only_drops_wrist():
    cfg = _parse(build_train_cmd(ARMS["A6"], Path("/d"), Path("/o"), 60000, 32))
    assert set(cfg.policy.input_features) == {"observation.images.front", "observation.state"}
    assert cfg.policy.input_features["observation.images.front"].shape == (3, 128, 128)
    assert cfg.policy.input_features["observation.state"].shape == (18,)


def test_arms_yaml_matches_code():
    on_disk = yaml.safe_load((ROOT / "configs" / "arms.yaml").read_text())
    assert on_disk == json.loads(json.dumps({k: asdict(a) for k, a in ARMS.items()}))


def test_dataset_dir():
    assert dataset_dir(Path("/x"), Arm("A3", "act", "TRAIN3")) == Path("/x/libero_spatial_TRAIN3")


def test_encoder_must_match_the_arm(tmp_path):
    for arm, extra in [("A5", []), ("A1", ["--encoder", "e.pt"])]:
        with pytest.raises(SystemExit):
            main(["--arm", arm, "--data", str(tmp_path), "--out", str(tmp_path / "o"), *extra])


def test_encoder_is_loaded_into_the_policy_lerobot_builds(monkeypatch):
    import sys

    from lerobot.scripts import lerobot_train as lt

    from viewshift import backbone, train

    calls = []
    monkeypatch.setattr(lt, "make_policy", lambda **kw: "policy")
    monkeypatch.setattr(lt, "main", lambda: calls.append((sys.argv[1:], lt.make_policy(cfg=1))))
    monkeypatch.setattr(backbone, "load_encoder", lambda p, path: calls.append((p, path)) or 1)
    train.run_with_encoder(["lerobot-train", "--x=1"], Path("e.pt"))
    assert calls == [("policy", Path("e.pt")), (["--x=1"], "policy")]
