"""Make MuJoCo render on the NVIDIA GPU on Kaggle.

Kaggle's and Colab's images register only Mesa's EGL vendor (CPU llvmpipe, ~5 LIBERO frames/s).
The NVIDIA EGL library is mounted (Kaggle: /usr/local/nvidia/lib64, Colab: /usr/lib64-nvidia)
but not registered. Pointing glvnd at it gives
~800 frames/s on a T4. Call setup_gpu_egl() before anything imports mujoco or robosuite.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

NVIDIA_EGL_CANDIDATES = (
    Path("/usr/local/nvidia/lib64/libEGL_nvidia.so.0"),  # Kaggle
    Path("/usr/lib64-nvidia/libEGL_nvidia.so.0"),  # Colab
)


def setup_gpu_egl() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    lib = next((p for p in NVIDIA_EGL_CANDIDATES if p.exists()), None)
    if "__EGL_VENDOR_LIBRARY_FILENAMES" in os.environ or lib is None:
        return
    icd = Path(tempfile.gettempdir()) / "10_nvidia_egl.json"
    icd.write_text(json.dumps({"file_format_version": "1.0.0",
                               "ICD": {"library_path": str(lib)}}))
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(icd)


def assert_gpu_renderer() -> str:
    """Raise if the current GL context renders on the CPU. Needs a current context."""
    from OpenGL import GL

    renderer = GL.glGetString(GL.GL_RENDERER).decode()
    if any(s in renderer.lower() for s in ("llvmpipe", "softpipe", "swrast")):
        raise RuntimeError(f"rendering on the CPU ({renderer}); call setup_gpu_egl() first")
    return renderer
