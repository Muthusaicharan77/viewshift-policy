import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from viewshift.camera import TEST12, TRAIN1, TRAIN3, TRAIN5, VIEW_SETS, V, look_at_point, orbit_pose


def look_quat(pos, target):
    """wxyz quaternion of a MuJoCo camera at pos looking at target (camera looks along -z), no roll."""
    f = (target - pos) / np.linalg.norm(target - pos)
    z = -f
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = R.from_matrix(np.column_stack([x, y, z])).as_quat()  # xyzw
    return np.array([q[3], q[0], q[1], q[2]])


def axes(quat_wxyz):
    w, x, y, z = quat_wxyz
    m = R.from_quat([x, y, z, w]).as_matrix()
    return m[:, 0], m[:, 1], m[:, 2]


TARGET = np.array([0.0, 0.0, 0.8])
POS = np.array([1.0, 0.0, 1.3])


def test_zero_shift_identity():
    q = look_quat(POS, TARGET)
    p2, q2 = orbit_pose(POS, q, TARGET, 0.0, 0.0)
    np.testing.assert_allclose(p2, POS, atol=1e-9)
    assert min(np.abs(q2 - q).max(), np.abs(q2 + q).max()) < 1e-9


def test_azimuth_90():
    pos = np.array([1.0, 0.0, 0.8])
    p2, _ = orbit_pose(pos, look_quat(pos + [0, 0, 1e-3], TARGET), TARGET, 90.0, 0.0)
    np.testing.assert_allclose(p2, [0.0, 1.0, 0.8], atol=1e-9)


@pytest.mark.parametrize("seed", range(20))
def test_distance_preserved(seed):
    rng = np.random.default_rng(seed)
    az, el = rng.uniform(-60, 60), rng.uniform(-20, 20)
    p2, _ = orbit_pose(POS, look_quat(POS, TARGET), TARGET, az, el)
    assert abs(np.linalg.norm(p2 - TARGET) - np.linalg.norm(POS - TARGET)) < 1e-9


@pytest.mark.parametrize("seed", range(20))
def test_still_points_at_target(seed):
    rng = np.random.default_rng(seed)
    az, el = rng.uniform(-60, 60), rng.uniform(-20, 20)
    p2, q2 = orbit_pose(POS, look_quat(POS, TARGET), TARGET, az, el)
    _, _, z = axes(q2)
    d = (TARGET - p2) / np.linalg.norm(TARGET - p2)
    assert np.arccos(np.clip(np.dot(-z, d), -1, 1)) < 1e-6


def test_elevation_positive_raises_camera():
    p2, _ = orbit_pose(POS, look_quat(POS, TARGET), TARGET, 0.0, 15.0)
    assert p2[2] > POS[2]


def test_no_roll():
    _, q2 = orbit_pose(POS, look_quat(POS, TARGET), TARGET, 35.0, 12.0)
    x, _, _ = axes(q2)
    assert abs(x[2]) < 1e-9


def test_look_at_point_hits_plane():
    q = look_quat(POS, TARGET)
    np.testing.assert_allclose(look_at_point(POS, q, plane_z=0.8), TARGET, atol=1e-9)


def test_view_sets_disjoint():
    assert {v.name for v in TEST12} & {v.name for v in TRAIN5} == {"az+0_el+0"}
    assert len({v.name for v in TEST12}) == 12
    assert [v.name for v in TRAIN1] == ["az+0_el+0"]
    assert {v.name for v in TRAIN3} == {"az+0_el+0", "az-40_el+0", "az+40_el+0"}
    assert len(TRAIN5) == 5 and set(VIEW_SETS) == {"TRAIN1", "TRAIN3", "TRAIN5", "TEST12"}
    assert V(30, 15).name == "az+30_el+15"


def test_view_groups():
    from viewshift.camera import HELDOUT_CLEAR, OCCLUDED

    assert len(HELDOUT_CLEAR) == 9 and len(OCCLUDED) == 2
    names = {v.name for v in HELDOUT_CLEAR} | {v.name for v in OCCLUDED} | {"az+0_el+0"}
    assert names == {v.name for v in TEST12}
    assert {v.name for v in OCCLUDED} == {"az-50_el+0", "az-60_el+0"}
