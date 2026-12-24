"""Which OpenGL implementation does MuJoCo / robosuite render with, and how fast?

Usage (Kaggle): MUJOCO_GL=egl python -m viewshift.glcheck
GPU rendering shows an NVIDIA renderer string and hundreds of frames/s at 128x128;
Mesa llvmpipe / softpipe means CPU rendering.
"""

from __future__ import annotations

import glob
import os
import subprocess
import time
from pathlib import Path

XML = """<mujoco><worldbody><light pos="0 0 3"/><geom type="plane" size="1 1 .1"/>
<geom type="box" pos="0 0 .1" size=".1 .1 .1" rgba="1 0 0 1"/>
<camera name="c" pos="0 -1 .5" xyaxes="1 0 0 0 .4 1"/></worldbody></mujoco>"""


def main() -> None:
    from viewshift.gl import setup_gpu_egl

    setup_gpu_egl()
    for k in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "MUJOCO_EGL_DEVICE_ID", "CUDA_VISIBLE_DEVICES",
              "__EGL_VENDOR_LIBRARY_FILENAMES", "__EGL_VENDOR_LIBRARY_DIRS"):
        print(f"{k}={os.environ.get(k)}")
    for d in ("/usr/share/glvnd/egl_vendor.d", "/etc/glvnd/egl_vendor.d"):
        for f in sorted(glob.glob(f"{d}/*.json")):
            print("egl vendor file:", f, Path(f).read_text().replace("\n", " "))
    libs = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, check=False).stdout
    print("libs:", sorted({ln.split()[0] for ln in libs.splitlines()
                           if any(s in ln for s in ("libEGL", "nvidia-egl", "GLX_nvidia", "libOSMesa"))}))

    import mujoco

    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 128, 128)
    from OpenGL import GL

    for name in ("GL_VENDOR", "GL_RENDERER", "GL_VERSION"):
        print(name, GL.glGetString(getattr(GL, name)))
    mujoco.mj_forward(m, d)
    t = time.perf_counter()
    for _ in range(300):
        r.update_scene(d, camera="c")
        r.render()
    print(f"mujoco.Renderer 128x128: {300 / (time.perf_counter() - t):.0f} frames/s")
    r.close()

    from robosuite.utils import binding_utils

    print("robosuite GLContext:", getattr(binding_utils, "GLContext", None))


if __name__ == "__main__":
    main()
