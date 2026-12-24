"""Re-render LIBERO demonstrations from moved cameras by replaying stored simulator states.

Frames for every view come from the same observation path the evaluation uses
(`observe` -> robosuite `_get_observations`), so training and test images match exactly.
Actions are never replayed: each frame sets the recorded flattened MuJoCo state.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from viewshift.camera import TEST12, ViewSpec, look_at_point, orbit_pose
from viewshift.gl import setup_gpu_egl
from viewshift.images import to_policy_image
from viewshift.libero_io import obs_to_state

CAMERA = "agentview"
FRONT_KEY = f"{CAMERA}_image"
WRIST_KEY = "robot0_eye_in_hand_image"


def _robosuite_env(env):
    return env.env if hasattr(env, "env") else env


def base_camera(env) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(pos, quat_wxyz, target) of the agentview camera as defined in the loaded model.

    target = where the optical axis meets the table plane (robosuite `table_offset` z if the env
    has it, else the end-effector height at reset)."""
    rs = _robosuite_env(env)
    model = rs.sim.model
    cid = model.camera_name2id(CAMERA)
    if int(model.cam_bodyid[cid]) != 0:
        raise RuntimeError("agentview camera is not attached to the world body")
    pos = np.array(model.cam_pos[cid], dtype=float)
    quat = np.array(model.cam_quat[cid], dtype=float)
    offset = getattr(rs, "table_offset", None)
    if offset is not None:
        plane_z = float(np.asarray(offset)[2])
    else:
        plane_z = float(rs.sim.data.site_xpos[rs.robots[0].eef_site_id][2])
    return pos, quat, look_at_point(pos, quat, plane_z)


def apply_view(env, view: ViewSpec, base: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
    """Move the agentview camera to `view` relative to `base` (from base_camera)."""
    rs = _robosuite_env(env)
    pos, quat, target = base
    new_pos, new_quat = orbit_pose(pos, quat, target, view.d_azimuth_deg, view.d_elevation_deg)
    cid = rs.sim.model.camera_name2id(CAMERA)
    rs.sim.model.cam_pos[cid] = new_pos
    rs.sim.model.cam_quat[cid] = new_quat
    rs.sim.forward()


def observe(env) -> dict:
    """Fresh observation dict for the current simulator state and camera poses."""
    return _robosuite_env(env)._get_observations(force_update=True)


def remap_asset_paths(xml: str, assets_root: Path) -> str:
    """Point mesh/texture files recorded on the dataset author's machine (".../assets/<rel>") at
    <assets_root>/<rel>. Paths without an "assets" segment are left alone."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml)
    asset = root.find("asset")
    for elem in [] if asset is None else [*asset.iter("mesh"), *asset.iter("texture")]:
        old = elem.get("file")
        if old is None or Path(old).exists():
            continue
        parts = old.split("/")
        if "assets" not in parts:
            continue
        rel = parts[len(parts) - 1 - parts[::-1].index("assets") + 1 :]
        new = Path(assets_root).joinpath(*rel)
        if not new.exists():
            raise FileNotFoundError(f"{old} -> {new}")
        elem.set("file", str(new))
    return ET.tostring(root, encoding="unicode")


def load_demo_model(env, model_xml: str) -> None:
    """Load the exact scene XML a demonstration was recorded in (as LIBERO's create_dataset.py)."""
    from libero.libero import get_assets_path
    from libero.libero.utils import utils as libero_utils

    rs = _robosuite_env(env)
    rs.reset()
    xml = libero_utils.postprocess_model_xml(model_xml, {})
    rs.reset_from_xml_string(remap_asset_paths(xml, Path(get_assets_path())))
    rs.sim.reset()


def rerender_demo(env, h5, demo_key: str, views: list[ViewSpec], task: str) -> dict:
    """All frames of one demo from each view. Keys: front:<view.name> (T,H,W,3) uint8,
    wrist (T,H,W,3) uint8, state (T,8) float32, action (T,7) float32, task str."""
    grp = h5["data"][demo_key]
    states = grp["states"][()]
    actions = np.asarray(grp["actions"][()], dtype=np.float32)
    load_demo_model(env, grp.attrs["model_file"])
    base = base_camera(env)
    rs = _robosuite_env(env)
    fronts = {v.name: [] for v in views}
    wrist, state = [], []
    for s in states:
        rs.sim.set_state_from_flattened(s)
        rs.sim.forward()
        for v in views:
            apply_view(env, v, base)
            fronts[v.name].append(to_policy_image(observe(env)[FRONT_KEY]))
        apply_view(env, ViewSpec("base", 0.0, 0.0), base)
        obs = observe(env)
        wrist.append(to_policy_image(obs[WRIST_KEY]))
        state.append(obs_to_state(obs))
    out = {f"front:{n}": np.stack(f) for n, f in fronts.items()}
    out.update(wrist=np.stack(wrist), state=np.stack(state), action=actions, task=task)
    return out


def preview_grid(env, h5, demo_key: str, views: list[ViewSpec], out_png: Path) -> None:
    """First frame of a demo from every view, tiled with labels, saved as PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = rerender_demo_first_frame(env, h5, demo_key, views)
    cols = 4
    rows = int(np.ceil(len(views) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, v in zip(np.ravel(axes), views, strict=False):
        ax.imshow(frames[v.name])
        ax.set_title(v.name, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=100)
    plt.close(fig)


def rerender_demo_first_frame(env, h5, demo_key: str, views: list[ViewSpec]) -> dict:
    grp = h5["data"][demo_key]
    load_demo_model(env, grp.attrs["model_file"])
    base = base_camera(env)
    rs = _robosuite_env(env)
    rs.sim.set_state_from_flattened(grp["states"][0])
    rs.sim.forward()
    out = {}
    for v in views:
        apply_view(env, v, base)
        out[v.name] = to_policy_image(observe(env)[FRONT_KEY])
    return out


def parse_views(spec: str) -> list[ViewSpec]:
    """'-45,0;-35,0;30,15' -> [V(-45,0), V(-35,0), V(30,15)]."""
    from viewshift.camera import V

    out = []
    for part in spec.split(";"):
        az, el = part.split(",")
        out.append(V(int(az), int(el)))
    return out


def task_view_grid(suite: str, data: Path, tasks: list[int], views: list[ViewSpec],
                   out_png: Path) -> None:
    """First frame of demo_0 of each task (rows) from each view (columns)."""
    import h5py
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from viewshift.libero_io import demo_files, make_env

    files = demo_files(suite, data)
    fig, axes = plt.subplots(len(tasks), len(views), figsize=(2.2 * len(views), 2.2 * len(tasks)),
                             squeeze=False)
    for i, t in enumerate(tasks):
        env = make_env(suite, t)
        env.reset()
        with h5py.File(files[t], "r") as h:
            frames = rerender_demo_first_frame(env, h, "demo_0", views)
        env.close()
        for j, v in enumerate(views):
            axes[i, j].imshow(frames[v.name])
            axes[i, j].set_title(f"task {t}  {v.name}", fontsize=7)
            axes[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(out_png, dpi=90)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Grid of first frames: tasks (rows) x views (cols).")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--tasks", default="0", help="comma-separated task ids")
    ap.add_argument("--views", default=None, help="'az,el;az,el;...' (default: TEST12)")
    a = ap.parse_args()
    setup_gpu_egl()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    views = parse_views(a.views) if a.views else TEST12
    task_view_grid(a.suite, a.data, [int(t) for t in a.tasks.split(",")], views, a.out)
    print("grid written:", a.out)


if __name__ == "__main__":
    main()
