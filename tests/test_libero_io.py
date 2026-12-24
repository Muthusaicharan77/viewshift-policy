import numpy as np

from viewshift.libero_io import horizon_from_lengths, obs_to_state


def test_obs_to_state_identity_quat():
    obs = {
        "robot0_eef_pos": np.array([0.1, 0.2, 0.3]),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),  # robosuite xyzw identity
        "robot0_gripper_qpos": np.array([0.04, -0.04]),
    }
    s = obs_to_state(obs)
    assert s.dtype == np.float32 and s.shape == (8,)
    np.testing.assert_allclose(s, [0.1, 0.2, 0.3, 0, 0, 0, 0.04, -0.04], atol=1e-6)


def test_obs_to_state_90deg_about_z():
    obs = {
        "robot0_eef_pos": np.zeros(3),
        "robot0_eef_quat": np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)]),
        "robot0_gripper_qpos": np.zeros(2),
    }
    np.testing.assert_allclose(obs_to_state(obs)[3:6], [0, 0, np.pi / 2], atol=1e-6)


def test_horizon_rounding():
    assert horizon_from_lengths([90, 120, 183]) == 220
    assert horizon_from_lengths([100]) == 120
