"""Camera viewpoints: orbit the third-person camera about a look-at point on the table.

Conventions: positions in world metres; quaternions in MuJoCo order (w, x, y, z); a MuJoCo
camera looks along its local -z axis with +y up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

_UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class ViewSpec:
    name: str
    d_azimuth_deg: float
    d_elevation_deg: float


def V(az: int, el: int) -> ViewSpec:
    return ViewSpec(f"az{az:+d}_el{el:+d}", float(az), float(el))


def _to_rot(quat_wxyz: np.ndarray) -> Rotation:
    w, x, y, z = quat_wxyz
    return Rotation.from_quat([x, y, z, w])


def _to_wxyz(rot: Rotation) -> np.ndarray:
    x, y, z, w = rot.as_quat()
    return np.array([w, x, y, z])


def look_at_point(pos: np.ndarray, quat_wxyz: np.ndarray, plane_z: float) -> np.ndarray:
    """Where the camera's optical axis (-z) meets the horizontal plane z = plane_z."""
    forward = -_to_rot(quat_wxyz).as_matrix()[:, 2]
    if abs(forward[2]) < 1e-12:
        raise ValueError("optical axis is parallel to the plane")
    t = (plane_z - pos[2]) / forward[2]
    if t <= 0:
        raise ValueError("plane is behind the camera")
    return np.asarray(pos, dtype=float) + t * forward


def orbit_pose(
    pos: np.ndarray, quat_wxyz: np.ndarray, target: np.ndarray, d_az_deg: float, d_el_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate the camera about the vertical axis through target by d_az, then raise it by d_el
    about the horizontal axis perpendicular to the camera-target direction. The orientation gets
    the same rotations, so a camera that looked at target still does, with no added roll."""
    pos = np.asarray(pos, dtype=float)
    target = np.asarray(target, dtype=float)
    r_az = Rotation.from_rotvec(np.deg2rad(d_az_deg) * _UP)
    rel = r_az.apply(pos - target)
    horiz = rel - rel[2] * _UP
    if np.linalg.norm(horiz) < 1e-12:
        raise ValueError("camera is directly above target; elevation axis undefined")
    # Positive elevation raises the camera: rotate about (up x horizontal-outward) negated.
    axis = np.cross(horiz, _UP)
    axis /= np.linalg.norm(axis)
    r_el = Rotation.from_rotvec(np.deg2rad(d_el_deg) * axis)
    r = r_el * r_az
    new_pos = target + r_el.apply(rel)
    new_rot = r * _to_rot(quat_wxyz)
    return new_pos, _to_wxyz(new_rot)


TRAIN1 = [V(0, 0)]
TRAIN3 = [V(0, 0), V(-40, 0), V(40, 0)]
TRAIN5 = [*TRAIN3, V(-20, 0), V(20, 0)]
TEST12 = (
    [V(0, 0)]
    + [V(a, 0) for a in (-60, -50, -30, -10, 10, 30, 50, 60)]
    + [V(0, 15), V(-30, 15), V(30, 15)]
)
# Held-out views split by visibility (preview 2026-12-24, docs/decisions.md): at az-50 and az-60
# the scene's cabinet hides the gripper and workspace.
OCCLUDED = [V(-50, 0), V(-60, 0)]
HELDOUT_CLEAR = [v for v in TEST12 if v.name != "az+0_el+0" and v not in OCCLUDED]
VIEW_SETS = {"TRAIN1": TRAIN1, "TRAIN3": TRAIN3, "TRAIN5": TRAIN5, "TEST12": TEST12}
