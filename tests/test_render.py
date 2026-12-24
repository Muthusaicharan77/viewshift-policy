"""Simulation tests for re-rendering. Run on Kaggle: MUJOCO_GL=egl pytest -m sim."""

import os
from pathlib import Path

import numpy as np
import pytest

# Never download multi-GB demos by accident (on the Pi /tmp is RAM): require LIBERO_DATA.
pytestmark = [
    pytest.mark.sim,
    pytest.mark.skipif("LIBERO_DATA" not in os.environ, reason="set LIBERO_DATA (Kaggle only)"),
]

DATA = Path(os.environ.get("LIBERO_DATA", "/nonexistent"))


@pytest.fixture(scope="module")
def env_and_demo():
    import h5py

    from viewshift.gl import setup_gpu_egl

    setup_gpu_egl()
    from viewshift.libero_io import demo_files, download_demos, make_env

    download_demos("libero_spatial", DATA)
    env = make_env("libero_spatial", 0)
    env.reset()
    h = h5py.File(demo_files("libero_spatial", DATA)[0], "r")
    yield env, h
    h.close()
    env.close()


def test_state_playback_exact(env_and_demo):
    from viewshift.render import _robosuite_env, load_demo_model

    env, h = env_and_demo
    grp = h["data"]["demo_0"]
    states = grp["states"][()]
    load_demo_model(env, grp.attrs["model_file"])
    sim = _robosuite_env(env).sim
    for t in (0, 50, len(states) - 1):
        sim.set_state_from_flattened(states[t])
        sim.forward()
        np.testing.assert_allclose(sim.get_state().flatten(), states[t], atol=1e-8)


def test_shifted_view_differs(env_and_demo):
    from viewshift.camera import V
    from viewshift.render import rerender_demo_first_frame

    env, h = env_and_demo
    f = rerender_demo_first_frame(env, h, "demo_0", [V(0, 0), V(30, 0)])
    assert f["az+0_el+0"].shape == (128, 128, 3)
    assert np.abs(f["az+0_el+0"].astype(int) - f["az+30_el+0"].astype(int)).mean() > 5


def test_base_view_restores_exactly(env_and_demo):
    from viewshift.camera import V
    from viewshift.render import rerender_demo_first_frame

    env, h = env_and_demo
    a = rerender_demo_first_frame(env, h, "demo_0", [V(0, 0), V(50, 15), V(0, 0)])
    # same name twice -> dict keeps the last; compare against a fresh base render
    b = rerender_demo_first_frame(env, h, "demo_0", [V(0, 0)])
    np.testing.assert_array_equal(a["az+0_el+0"], b["az+0_el+0"])


def test_rerender_base_view_matches_recorded(env_and_demo):
    from viewshift.camera import V
    from viewshift.images import to_policy_image
    from viewshift.render import rerender_demo_first_frame

    env, h = env_and_demo
    obs = h["data"]["demo_0"].get("obs")
    if obs is None or "agentview_rgb" not in obs:
        pytest.skip("demo file has no recorded agentview_rgb frames")
    rec = obs["agentview_rgb"][0]
    ours = rerender_demo_first_frame(env, h, "demo_0", [V(0, 0)])["az+0_el+0"]
    if rec.shape != ours.shape:
        pytest.skip(f"recorded frames are {rec.shape}, ours {ours.shape}")
    diffs = {
        "same_convention": np.abs(to_policy_image(rec).astype(int) - ours.astype(int)).mean(),
        "raw": np.abs(rec.astype(int) - ours.astype(int)).mean(),
    }
    print("recorded-frame diffs:", diffs)
    assert diffs["same_convention"] < 3, diffs


def test_rerender_demo_shapes(env_and_demo):
    from viewshift.camera import TRAIN3
    from viewshift.render import rerender_demo

    env, h = env_and_demo
    out = rerender_demo(env, h, "demo_0", TRAIN3, task="t")
    T = len(h["data"]["demo_0"]["actions"])
    for v in TRAIN3:
        assert out[f"front:{v.name}"].shape == (T, 128, 128, 3)
    assert out["wrist"].shape == (T, 128, 128, 3)
    assert out["state"].shape == (T, 8) and out["action"].shape == (T, 7)
