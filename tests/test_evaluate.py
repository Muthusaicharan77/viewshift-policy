import os
from pathlib import Path

import numpy as np
import pytest

from viewshift.camera import TEST12, V
from viewshift.evaluate import done_keys, load_episodes, plan, run_episode, torch_policy_fn
from viewshift.task_input import one_hot

LINE = '{"view":"az+0_el+0","task_id":0,"init_id":0,"seed":0,"success":true}\n'


def test_jsonl_resume(tmp_path):
    p = tmp_path / "e.jsonl"
    p.write_text(LINE)
    assert done_keys(p) == {("az+0_el+0", 0, 0, 0)}
    assert done_keys(tmp_path / "missing.jsonl") == set()


def test_truncated_last_line_is_dropped(tmp_path):
    p = tmp_path / "e.jsonl"
    p.write_text(LINE + '{"view":"az+0_el')
    assert len(load_episodes(p)) == 1
    assert p.read_text() == LINE  # repaired, so appending stays valid


def test_shards_partition_all_episodes():
    full = plan(TEST12, range(10), range(10))
    assert len(full) == 1200
    shards = [plan(TEST12, range(10), range(10), shard=(i, 4)) for i in range(4)]
    keys = [(v.name, t, i) for s in shards for v, t, i in s]
    assert len(keys) == len(set(keys)) == 1200
    assert {len(s) for s in shards} == {300}


@pytest.mark.parametrize(("cameras", "dim"),
                         [(("front", "wrist"), 18), (("front",), 18), (("front", "wrist"), 8)])
def test_torch_policy_fn_loads_checkpoint(tmp_path, cameras, dim):
    import torch
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    img = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 128, 128))
    inputs = {f"observation.images.{c}": img for c in cameras}
    inputs["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(dim,))
    cfg = ACTConfig(
        input_features=inputs,
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        chunk_size=4, n_action_steps=4, dim_model=32, n_heads=2, dim_feedforward=32,
        n_encoder_layers=1, n_vae_encoder_layers=1, latent_dim=4,
        pretrained_backbone_weights=None, device="cpu", push_to_hub=False)
    stats = {k: {"mean": torch.zeros(3, 1, 1), "std": torch.ones(3, 1, 1)}
             for k in inputs if "images" in k}
    stats["observation.state"] = {"mean": torch.zeros(dim), "std": torch.ones(dim)}
    stats["action"] = {"mean": torch.full((7,), 5.0), "std": torch.full((7,), 1e-3)}
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
    ACTPolicy(cfg).save_pretrained(tmp_path)
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)

    fn = torch_policy_fn(tmp_path)
    fn.reset(0)
    obs = {"front": np.zeros((128, 128, 3), np.uint8), "wrist": np.zeros((128, 128, 3), np.uint8),
           "state": np.zeros(8, np.float32), "task": "t", "task_id": 7}
    seen = []
    select = fn.policy.select_action
    fn.policy.select_action = lambda b: seen.append(b["observation.state"][0].tolist()) or select(b)
    a = fn(obs)
    assert seen == [([0.0] * 8 + one_hot(7).tolist())[:dim]]
    assert a.shape == (7,)
    np.testing.assert_allclose(a, 5.0, atol=0.1)  # un-normalised with the saved action stats
    fn.reset(0)
    np.testing.assert_array_equal(fn(obs), a)


def _tiny_act(path, chunk):
    import torch
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    inputs = {"observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 128, 128)),
              "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(18,))}
    cfg = ACTConfig(
        input_features=inputs,
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        chunk_size=chunk, n_action_steps=chunk, dim_model=32, n_heads=2, dim_feedforward=32,
        n_encoder_layers=1, n_vae_encoder_layers=1, latent_dim=4,
        pretrained_backbone_weights=None, device="cpu", push_to_hub=False)
    stats = {"observation.images.front": {"mean": torch.zeros(3, 1, 1), "std": torch.ones(3, 1, 1)},
             "observation.state": {"mean": torch.zeros(18), "std": torch.ones(18)},
             "action": {"mean": torch.zeros(7), "std": torch.ones(7)}}
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
    ACTPolicy(cfg).save_pretrained(path)
    pre.save_pretrained(path)
    post.save_pretrained(path)


@pytest.mark.parametrize(("override", "plans"), [(None, 2), (2, 4)])
def test_n_action_steps_override(tmp_path, override, plans):
    """A checkpoint trained to predict 4 moves replans every `override` moves when asked."""
    _tiny_act(tmp_path, chunk=4)
    fn = torch_policy_fn(tmp_path, n_action_steps=override)
    assert fn.n_action_steps == (override or 4)
    fn.reset(0)
    calls = []
    predict = fn.policy.predict_action_chunk
    fn.policy.predict_action_chunk = lambda b: calls.append(1) or predict(b)
    obs = {"front": np.zeros((128, 128, 3), np.uint8), "state": np.zeros(8, np.float32),
           "task": "t", "task_id": 0}
    for _ in range(8):
        fn(obs)
    assert len(calls) == plans


needs_data = pytest.mark.skipif("LIBERO_DATA" not in os.environ,
                                reason="set LIBERO_DATA (Kaggle only)")


@pytest.fixture(scope="module")
def env():
    from viewshift.gl import setup_gpu_egl

    setup_gpu_egl()
    from viewshift.libero_io import make_env

    e = make_env("libero_spatial", 0)
    e.reset()
    yield e
    e.close()


class _Recorder:
    """Policy stand-in: stores what the policy would see and never moves."""

    def __init__(self):
        self.seen = []

    def reset(self, seed):
        self.seen = []

    def __call__(self, obs):
        self.seen.append(obs)
        return np.array([0, 0, 0, 0, 0, 0, -1.0])


@pytest.mark.sim
@needs_data
def test_view_survives_reset(env):
    from viewshift.camera import orbit_pose
    from viewshift.libero_io import get_init_states
    from viewshift.render import _robosuite_env, base_camera

    base, init, rec = base_camera(env), get_init_states("libero_spatial", 0)[0], _Recorder()
    frames = {}
    for view in (V(0, 0), V(30, 0), V(30, 0)):  # twice: offsets must not accumulate
        run_episode(env, rec, view, base, init, horizon=3, task_id=7)
        assert rec.seen[-1]["task_id"] == 7
        frames[view.name] = rec.seen[-1]["front"].astype(int)
        m = _robosuite_env(env).sim.model
        want, _q = orbit_pose(*base, view.d_azimuth_deg, view.d_elevation_deg)
        np.testing.assert_allclose(m.cam_pos[m.camera_name2id("agentview")], want, atol=1e-9)
    assert np.abs(frames["az+0_el+0"] - frames["az+30_el+0"]).mean() > 5


@pytest.mark.sim
@needs_data
def test_eval_image_matches_render_path(env):
    import h5py

    from viewshift.evaluate import policy_obs
    from viewshift.libero_io import demo_files, download_demos
    from viewshift.render import (
        _robosuite_env,
        apply_view,
        base_camera,
        load_demo_model,
        rerender_demo,
    )

    data = Path(os.environ["LIBERO_DATA"])
    download_demos("libero_spatial", data)
    env.reset()
    eval_base = base_camera(env)
    with h5py.File(demo_files("libero_spatial", data)[0], "r") as h:
        out = rerender_demo(env, h, "demo_0", [V(30, 0)], task="t")
        grp = h["data"]["demo_0"]
        load_demo_model(env, grp.attrs["model_file"])
        demo_base = base_camera(env)
        for a, b in zip(eval_base, demo_base, strict=True):  # same camera in both scenes
            np.testing.assert_allclose(a, b, atol=1e-6)
        sim_ = _robosuite_env(env).sim
        sim_.set_state_from_flattened(grp["states"][20])
        sim_.forward()
        apply_view(env, V(30, 0), demo_base)
        obs = policy_obs(env, "t", 0)
    np.testing.assert_array_equal(obs["front"], out["front:az+30_el+0"][20])
    np.testing.assert_array_equal(obs["wrist"], out["wrist"][20])
    np.testing.assert_array_equal(obs["state"], out["state"][20])


def test_torch_policy_fn_runs_diffusion_policy(tmp_path):
    """D1 and D2 go through the same loader: a small Diffusion Policy with the task input, both
    cameras and 10 executed moves per prediction."""
    import torch
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    img = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 128, 128))
    inputs = {f"observation.images.{c}": img for c in ("front", "wrist")}
    inputs["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(18,))
    cfg = DiffusionConfig(
        input_features=inputs,
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        down_dims=(16, 32, 64), n_action_steps=10, noise_scheduler_type="DDIM",
        num_inference_steps=2, pretrained_backbone_weights=None, device="cpu", push_to_hub=False)
    stats = {k: {"mean": torch.zeros(3, 1, 1), "std": torch.ones(3, 1, 1)}
             for k in inputs if "images" in k}
    stats["observation.state"] = {"min": torch.full((18,), -1.0), "max": torch.ones(18),
                                  "mean": torch.zeros(18), "std": torch.ones(18)}
    stats["action"] = {"min": torch.full((7,), -1.0), "max": torch.full((7,), 1.0),
                       "mean": torch.zeros(7), "std": torch.ones(7)}
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
    DiffusionPolicy(cfg).save_pretrained(tmp_path)
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)

    fn = torch_policy_fn(tmp_path)
    fn.reset(0)
    obs = {"front": np.zeros((128, 128, 3), np.uint8), "wrist": np.zeros((128, 128, 3), np.uint8),
           "state": np.zeros(8, np.float32), "task": "t", "task_id": 3}
    acts = [fn(obs) for _ in range(12)]
    assert all(a.shape == (7,) and np.isfinite(a).all() for a in acts)
    assert fn.policy.config.n_action_steps == 10
