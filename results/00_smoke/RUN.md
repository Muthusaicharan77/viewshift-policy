# 00 smoke test

- Notebook: `viewshift-policy-00-smoke` (private, interactive draft session, GPU T4 x2, internet on)
- Date: 2026-12-24
- Commits: smoke run at `b8363a2`; GPU-rendering re-check and sim tests at `86c8d30` and `43c4c47`
- Command: `python -m viewshift.smoke --out /kaggle/working/00_smoke --data /tmp/libero`
- Install: `pip install -e ".[kaggle]"`; Kaggle's preinstalled torch 2.11.0+cu130 kept

## Results

See `env.json`. It was transcribed from the notebook output: the draft session's file was lost
when the session stopped. Later runs are saved as notebook versions so their outputs persist.

## Finding: rendering ran on the CPU

The first run measured 5.4 rendered frames/s and 2.9 env steps/s. `python -m viewshift.glcheck`
showed `GL_RENDERER = llvmpipe`: Kaggle's image registers only Mesa's EGL vendor file
(`/usr/share/glvnd/egl_vendor.d/50_mesa.json`). The NVIDIA EGL library is mounted at
`/usr/local/nvidia/lib64/libEGL_nvidia.so.0` but not registered.

Fix (`viewshift/gl.py`, `86c8d30`): write a glvnd vendor file for that library and set
`__EGL_VENDOR_LIBRARY_FILENAMES`. `LD_LIBRARY_PATH` is not needed. Called automatically by the
smoke, render and glcheck entry points. The smoke test now fails if the renderer is a CPU one.

| | CPU (llvmpipe) | GPU (T4) |
|---|---|---|
| LIBERO render, 128x128 | 5.4 frames/s | 787 frames/s |
| env.step (two 128x128 cameras) | 2.9 /s | 25.4 /s |

## Training throughput (synthetic batches, batch 32, T4, no data loading)

| Policy | Params | it/s |
|---|---|---|
| ACT (chunk 50) | 51.6 M | 5.70 |
| Diffusion Policy (n_obs 2, horizon 64, DDIM) | 277.9 M | 1.06 |

These exclude video decoding and data loading, so real training is at most this fast.
Budget consequences: `docs/budget.md`.
