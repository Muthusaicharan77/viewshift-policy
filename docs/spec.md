# Build spec: ViewShift — viewpoint-robust robot imitation learning on the edge

Personal portfolio project.

Written 2026-12-24.

> **For the coding session:** save this spec in the repo as `docs/spec.md`. Use
> `superpowers:writing-plans` to make the implementation plan, then
> `superpowers:executing-plans` or `superpowers:subagent-driven-development` to build it
> task by task. At tasks marked "who: him", ask him and wait.

## Goal and definition of done

Build `viewshift-policy` (Python package `viewshift`), a public repo for a
**simulation study**: small visuomotor policies (ACT, Diffusion Policy) trained on LIBERO-Spatial
lose most of their success when the third-person camera moves to a viewpoint not seen in
training. The study measures how much of that loss three fixes recover (image augmentation,
multi-view training from re-rendered demonstrations, cross-view contrastive pre-training of the
vision encoder), then compresses the best policy to ONNX INT8 and times it on a Raspberry Pi 5
CPU.

At the end the repo has:
- `results/` with one folder per run (`RUN.md` with Kaggle version URL, commit hash, config;
  `episodes.jsonl` per evaluation; training logs), and nothing in the README that no file there
  supports.
- README with: question, setup, **success-vs-camera-shift plot** (one line per training setup),
  the **main result table** (T11), the **edge table** (T13), limits, how to reproduce.
- A demo GIF: one task from three viewpoints, single-view policy beside the best policy.

Done means:
1. `pytest -m "not sim"` passes on the Pi and in GitHub Actions (CI green on `main`).
2. `python -m viewshift.report --check` exits 0: every cell of both README tables is recomputed
   from `results/**/episodes.jsonl` / `results/edge/*.json` and matches the README.
3. Main table has at least arms A1, A2, A4, A5 evaluated on all 12 views (T10); edge table has
   FP32 and one INT8 row with Pi latency and closed-loop success.
4. Tag `v1.0` pushed. A null or negative result is published as such.

## What changed from the plan

- **The viewpoint drop for small policies is already published.** MINERVA (Sep 2026) reports
  that compact LIBERO policies (0.54M–4.89M params, 95–97% on standard LIBERO) score 11.5%,
  18.5% and 34.6% on the LIBERO-Plus camera dimension ([arXiv 2609.03715](https://arxiv.org/html/2609.03715v1)).
  H1 is therefore context, not a contribution; the README cites it and the study focuses on
  recovery (H2, H3) and edge cost (H4).
- **Main test set is our own camera-orbit grid, not LIBERO-Plus.** The LIBERO-Plus repository
  has no licence file (GitHub API `license: null`, checked 2026-12-24), its perturbations are
  not parameterized by angle, and it replaces the LIBERO package. We generate controlled
  viewpoints in LIBERO itself (exact azimuth/elevation shifts), which the success-vs-shift plot
  needs. LIBERO-Plus camera tasks become an optional secondary check (T14), installed from its
  repo inside a notebook, never copied into ours.
- **One suite, own dataset.** Training data is re-rendered from the original LIBERO HDF5
  demonstrations (they store flattened MuJoCo states, CC BY 4.0) for `libero_spatial` only
  (10 tasks × 50 demos), at 128×128, so every arm (single-view and multi-view) comes from the
  same renderer and image pipeline. `lerobot/libero` (256×256, fixed two cameras) is not used.
- **SmolVLA is out of scope.** No built-in ONNX export exists in LeRobot ([issue #3146](https://github.com/huggingface/lerobot/issues/3146), open), and
  a community report measures `smolvla_base` at 1.63 s P50 on an ARM64 laptop CPU even after
  optimization — far from real time on a Pi. Its T4 fine-tune time is also unknown. It may be
  added after v1.0; nothing in this spec depends on it.
- **Evaluation runs in CPU-only Kaggle sessions** (no GPU quota) with our own harness, because
  `lerobot-eval` cannot move cameras.
- **Equal compute per arm:** every ACT arm trains the same number of steps at the same batch
  size, so multi-view arms do not get more gradient updates.

## Checked facts

| Fact | Value | Source | Checked |
|---|---|---|---|
| LeRobot release | 0.7.1, pure-Python wheel, `requires_python >=3.12`, Apache-2.0 | [PyPI](https://pypi.org/project/lerobot/0.7.1/) | 2026-12-24 |
| LeRobot torch pins | `torch>=2.7,<2.16`, `torchvision>=0.22,<0.30` | PyPI requires_dist | 2026-12-24 |
| `lerobot[libero]` extra | pulls `hf-libero>=0.1.5,<0.2.0` (Linux only) | [pyproject v0.7.1](https://github.com/huggingface/lerobot/blob/v0.7.1/pyproject.toml) | 2026-12-24 |
| hf-libero | 0.1.6, MIT; pins `robosuite==1.4.0`, `mujoco>=3.0,<3.4`, `bddl==1.0.1` | [PyPI](https://pypi.org/project/hf-libero/) | 2026-12-24 |
| robosuite 1.4.0 deps | numpy, numba, scipy, mujoco, Pillow, opencv-python | PyPI | 2026-12-24 |
| robosuite camera mover | `robosuite.utils.camera_utils.CameraMover.set_camera_pose(pos, quat)` and `DemoPlaybackCameraMover` exist in v1.4.0 | [camera_utils.py v1.4.0](https://github.com/ARISE-Initiative/robosuite/blob/v1.4.0/robosuite/utils/camera_utils.py) | 2026-12-24 |
| LIBERO demo HDF5 | `data/<demo>/states` (flattened MuJoCo states), `data/<demo>/actions`, attr `model_file` (XML); LIBERO's own `create_dataset.py` replays states with `env.reset_from_xml_string` + `env.sim.set_state_from_flattened` and checks playback error | [create_dataset.py](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/scripts/create_dataset.py) | 2026-12-24 |
| LIBERO demos download | HF dataset `yifengzhu-hf/LIBERO-datasets`, files `libero_spatial/*_demo.hdf5` (132 files total); LIBERO README: datasets CC BY 4.0, code MIT | [HF](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets), [LIBERO README](https://github.com/Lifelong-Robot-Learning/LIBERO) | 2026-12-24 |
| LIBERO env default render | `OffScreenRenderEnv`, cameras `agentview` + wrist, `camera_heights=128` | [env_wrapper.py](https://github.com/huggingface/LIBERO/blob/main/libero/libero/envs/env_wrapper.py) | 2026-12-24 |
| LIBERO fixed init states | `task_suite.get_task_init_states(task_id)`; `env.set_init_state(...)` | LIBERO README | 2026-12-24 |
| LeRobot LIBERO obs/action format | state 8-dim (eef pos, axis-angle, gripper qpos ×2); action `Box(-1,1,(7,))` | [LeRobot LIBERO docs](https://huggingface.co/docs/lerobot/libero) | 2026-12-24 |
| Success CI convention | LeRobot reports 95% Wilson interval | LeRobot LIBERO docs | 2026-12-24 |
| ACT defaults (v0.7.1) | `n_obs_steps=1, chunk_size=100, n_action_steps=100, vision_backbone="resnet18"`, ImageNet weights, `dim_model=512`, 4 enc / 1 dec layers, `use_vae=True`, `optimizer_lr=1e-5`; backbone at `model.backbone` (`IntermediateLayerGetter`, layer4) | [configuration_act.py](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/policies/act/configuration_act.py), modeling_act.py:343 | 2026-12-24 |
| Diffusion defaults (v0.7.1) | `n_obs_steps=2, horizon=64, n_action_steps=32`, resnet18, `down_dims=(512,1024,2048)`, `noise_scheduler_type="DDPM"`, `num_train_timesteps=100`, `optimizer_lr=1e-4`; encoder at `diffusion.rgb_encoder` | configuration_diffusion.py, modeling_diffusion.py:221 | 2026-12-24 |
| Train defaults | `steps=100_000, batch_size=8, save_freq=20_000, seed=1000, num_workers=4`; `--dataset.root` exists | configs/train.py, configs/default.py | 2026-12-24 |
| Built-in image transforms | `--dataset.image_transforms.enable` (default False), `max_num_transforms=3`, includes `RandomAffine` (default degrees ±5, translate 0.05) | transforms/transforms.py v0.7.1 | 2026-12-24 |
| Dataset writer API | `LeRobotDataset.create(repo_id, fps, features, root=..., use_videos=True, ...)`, `add_frame(frame)` (needs `"task"` key), `save_episode()`, `finalize()` (required) | lerobot_dataset.py v0.7.1 | 2026-12-24 |
| ONNX export in LeRobot | none built in; issue #3146 open | [issue](https://github.com/huggingface/lerobot/issues/3146) | 2026-12-24 |
| Pi wheels (aarch64, cp313) | torch 2.14.0 ✓, torchvision 0.29.0 ✓ (pins torch==2.14.0), onnxruntime 1.32.0 ✓, onnx 1.24.0 (cp312-abi3) ✓, numpy 2.5.0 ✓, h5py 3.16.0 ✓, matplotlib 3.11.2 ✓, mujoco 3.3.7 ✓, optuna 5.1.0 pure ✓; torchvision 0.29.2 has **no** aarch64 cp313 wheel | PyPI JSON | 2026-12-24 |
| Reference numbers | LIBERO-Plus leaderboard, Camera column: OpenVLA 0.8, OpenVLA-OFT 56.4, π₀ 13.8, π₀-Fast 65.1, OpenVLA-OFT+ (mix-SFT on LIBERO-Plus) 92.8; MINERVA small policies 11.5 / 18.5 / 34.6 | [LIBERO-Plus README](https://github.com/sylvestf/LIBERO-plus), MINERVA | 2026-12-24 |
| Kaggle limits | saved run ≤ 12 h; idle stop 60 min; weekly GPU quota 30 h (his Kaggle settings page) | Kaggle settings and Kaggle docs | 2026-12-24 |
| LIBERO control frequency | 20 Hz **unchecked** → T3 prints `env.control_freq` | — | T3 |
| `libero_spatial` eval horizon | 220 steps + 10 settle steps, as in OpenVLA's LIBERO eval script **unchecked** → T3 measures demo lengths; horizon = max demo length × 1.2, rounded up to 10 | — | T3 |
| Kaggle torch / CUDA driver | **unchecked** → T3 prints `torch.__version__`, `torch.version.cuda`, `nvidia-smi` | — | T3 |
| MuJoCo EGL on Kaggle | **unchecked** → T3 | — | T3 |
| Image orientation | robosuite offscreen images are upside-down; LIBERO pipelines flip them **unchecked** → T5 test fixes one convention and uses it in render and eval | — | T5 |
| LeRobot 0.7.1 pre/post processors | policy checkpoints save normalization processors; exact load API **unchecked** → T8 mirrors `scripts/lerobot_eval.py` v0.7.1 | — | T8 |
| Timing | ACT / DP training it/s on T4 at 128×128, render fps, sim steps/s **unchecked** → T3, T7 | — | T3/T7 |

## Where things run

- **Raspberry Pi 5** (development machine; arm64, Python 3.13, CPU, 8 GB, shared with
  other background jobs): all code and unit tests (`pytest -m "not sim"`), camera geometry, report and
  plots, ONNX export of downloaded checkpoints, ONNX Runtime latency benchmarks, quantization
  search's latency objective. No simulation (MuJoCo works on aarch64, but EGL/osmesa on the Pi is
  not needed and would load the machine), no training.
- **Kaggle GPU (T4)**: demo re-rendering (needs EGL), dataset building, policy training,
  contrastive pre-training.
- **Kaggle CPU-only sessions** (no GPU quota): all closed-loop evaluations and the quantized
  closed-loop checks.
- **Code to Kaggle:** the repo is public before the first Kaggle run; each notebook's first
  cell clones it at a pinned commit (`git clone ... && git checkout <hash>`) and runs
  `pip install -e ".[kaggle]"`. Notebooks are thin: they call `python -m viewshift.<module>`.
- **Results back:** each notebook writes to `/kaggle/working/<run-name>/`. The coding agent
  downloads only metrics, logs, plots, small checkpoints (< 50 MB) and demo frames from the
  Output tab into `results/<run-name>/`.
- **Between sessions:** the rendered dataset and checkpoints persist as Kaggle notebook outputs
  attached as inputs to later notebooks (or a private Kaggle dataset, if approved in the
  /build decision sheet). Training resumes from the last `save_freq` checkpoint with LeRobot's
  `--resume=true`.

## Steps only he can do

1. Approve the /build decision sheet (repo name, licence MIT for code, public repo, push
   policy, Kaggle notebook names and privacy, GPU-hour budget and per-run cap, cut order).
2. Confirm his Kaggle account is phone-verified (GPU + internet in notebooks) and check his
   real weekly GPU quota on the Kaggle settings page; tell the agent the number.
3. Make the GitHub repo public before the first Kaggle run (or approve the agent doing it with
   `gh repo edit --visibility public`).
4. Inspect the viewpoint preview grid (T6) and approve the 12 test viewpoints.
5. Approve the README wording for what the project is (proposed: "a simulation study of
   viewpoint robustness for small robot manipulation policies; not deployed on a physical
   robot").
6. Approve the entries for his project record at the end.

No tokens are needed: all data is public on Hugging Face. If an HF token is ever required, he
adds it as a Kaggle secret himself.

## Environment

**Pi 5 (Python 3.13 venv at `.venv`):**
```
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu \
  || pip install torch==2.14.0 torchvision==0.29.0
pip install -e ".[pi,dev]"
```
`[pi]` = `lerobot==0.7.1, onnx==1.24.0, onnxruntime==1.32.0, optuna==5.1.0, numpy==2.5.0,
h5py==3.16.0, matplotlib==3.11.2, scipy` (scipy: pin the newest version with an aarch64 cp313
wheel, check on PyPI in T1). `[dev]` = `pytest==9.2.0, ruff`.
Smoke test: `python -c "import torch, lerobot, onnxruntime; from lerobot.policies.act.modeling_act import ACTPolicy; print('ok')"`.

**Kaggle notebook (GPU or CPU session):**
```
!git clone https://github.com/<user>/<repo>.git && cd <repo> && git checkout <hash>
!pip install -e "<repo>[kaggle]"      # lerobot[libero]==0.7.1, h5py, onnx, onnxruntime
%env MUJOCO_GL=egl
```
Do **not** reinstall torch on Kaggle if the preinstalled version satisfies `>=2.7,<2.16`
(avoids a CUDA-driver mismatch); T3 records what pip resolved. Smoke test = T3.

## Global constraints

- Python 3.13 on the Pi, Kaggle's Python on Kaggle; `lerobot==0.7.1` everywhere; torch 2.14.0 on
  the Pi.
- Headless only: `MUJOCO_GL=egl` on Kaggle; no display anywhere.
- Suite `libero_spatial` only; images 128×128 RGB uint8 for every camera, train and eval.
- Training: same `steps` and `batch_size` for all arms of one policy type; seed 1000 unless a
  seed sweep is run.
- One Kaggle run ≤ the approved per-run cap and ≤ 11 h (1 h margin under Kaggle's 12 h).
- Data: LIBERO demos CC BY 4.0 → attribute in README; never commit HDF5 files, rendered
  datasets or LIBERO-Plus files; checkpoints over 50 MB stay on Kaggle.
- No employer, company or posting name anywhere in the repo.
- README describes a simulation study; every number comes from `results/`.

## Failure modes to test

1. **Image orientation or channel order differs between rendered training data and live
   evaluation** (policy sees flipped images at test time; success collapses for every arm).
   Expected: one function `to_policy_image(raw) -> uint8 HWC` used by both; a sim test renders
   the same state via the renderer path and the eval path and asserts pixel equality. Owner: T5,
   T8.
2. **Camera pose silently reset by `env.reset()` / `set_init_state()`** (LIBERO rebuilds the
   model on hard reset), so "shifted" evaluations actually use the base view. Expected:
   `apply_view` is called after every reset and init-state load; a sim test asserts the shifted
   image differs from the base image (mean abs diff > 5) and that `sim.model.cam_pos` equals the
   requested pose. Owner: T8.
3. **Replay drift when re-rendering demos** (states set per step are fine, but actions replayed
   open-loop drift). Expected: rendering uses `set_state_from_flattened(states[t])` per frame,
   never action replay; test asserts max state error 0. Owner: T5.
4. **Episode shorter than the action chunk / horizon** (`drop_n_last_frames` and chunk padding).
   Expected: dataset builder records each episode's length; training config check rejects
   `chunk_size` > shortest episode; test with a synthetic 15-frame episode. Owner: T6.
5. **Resumed Kaggle training loses optimizer/scheduler state or restarts step count.** Expected:
   resume uses `--resume=true` with the checkpoint dir; T7's check compares logged step after
   resume = saved step + log_freq. Owner: T7.

## Repo layout

```
viewshift/
  __init__.py
  camera.py          ViewSpec, orbit math, look-at point, view sets (TRAIN1/3/5, TEST12)
  images.py          to_policy_image(): the one image convention
  libero_io.py       open LIBERO HDF5, list demos, build env for a task, state->obs helpers
  render.py          re-render one demo from a list of views (states, not actions)
  build_dataset.py   CLI: suite + view set -> LeRobotDataset v3.0 on disk
  pretrain.py        cross-view InfoNCE pre-training of a resnet18 encoder; CLI
  backbone.py        load pre-trained encoder weights into ACT / Diffusion policies
  train.py           CLI wrapper around lerobot-train with this project's arm configs
  arms.py            arm definitions A1..A6, D1, D2 (dataset, policy type, overrides)
  evaluate.py        closed-loop eval over views x tasks x init states -> episodes.jsonl
  stats.py           Wilson interval, pooling, bootstrap difference between arms
  report.py          tables + plot from results/; --check validates README cells
  export_onnx.py     ACT/DP inference wrappers -> ONNX; parity check
  quantize.py        static INT8 with per-group FP32 fallback; NSGA-III search
  bench.py           ONNX Runtime latency on the Pi (threads 1 and 4)
  demo.py            side-by-side GIF from saved rollout frames
tests/               one test file per module (test_camera.py, ...); sim tests marked @pytest.mark.sim
notebooks/           thin Kaggle notebooks, one per run type (smoke, render, train, eval, pretrain)
configs/arms.yaml    arm table (mirrors arms.py constants; test asserts equality)
results/<run>/       RUN.md, logs, episodes.jsonl, metrics.json, small checkpoints
docs/spec.md, docs/decisions.md, docs/plan.md
README.md, LICENSE (MIT), pyproject.toml, .github/workflows/ci.yml, .gitignore
```

## Tasks

### T1 Repo skeleton and Pi environment (who: agent, 1 h, runs on: Pi)
- Goal: an installable package with CI that runs the non-sim tests.
- Files: Create `pyproject.toml` (extras `pi`, `kaggle`, `dev`; pytest marker `sim`),
  `viewshift/__init__.py`, `tests/test_env.py`, `.github/workflows/ci.yml` (ubuntu, Python 3.12,
  CPU torch 2.14.0, `pip install -e ".[pi,dev]"`, `pytest -m "not sim"`, `ruff check`),
  `.gitignore` (data/, *.hdf5, outputs/, checkpoints > 50 MB, .env, kaggle.json, tokens).
- Tests: `test_imports` imports torch, lerobot, onnxruntime, optuna; asserts
  `lerobot.__version__ == "0.7.1"` (or reads it via `importlib.metadata`).
- Steps: [ ] write test / [ ] run, expect FAIL / [ ] create pyproject + venv per Environment /
  [ ] run, expect PASS / [ ] pin scipy (newest aarch64 cp313 wheel) / [ ] commit, push, CI green.
- Check: `pytest -m "not sim"` passes on the Pi; `gh run list` shows CI success.
- If it fails: lerobot's base deps fail on aarch64 → record which package, ask him.

### T2 Kaggle account readiness (who: him, 10 min)
- Steps: confirm phone verification; read weekly GPU quota from Kaggle settings; make the repo
  public (or approve the agent doing it).
- Check: he reports the quota number; repo visibility is public.

### T3 Kaggle smoke test and timing (who: agent, 1.5 h, runs on: Kaggle GPU)
- Goal: prove the Kaggle stack works and measure the numbers this spec leaves unchecked.
- Files: Create `notebooks/00_smoke.ipynb`, `viewshift/libero_io.py` (functions below),
  `results/00_smoke/RUN.md`, `results/00_smoke/env.json`.
- Interfaces: Produces `make_env(suite: str, task_id: int, size: int = 128) -> OffScreenRenderEnv`,
  `get_init_states(suite, task_id) -> np.ndarray`, `demo_files(suite, root) -> list[Path]`.
- Steps:
  - [ ] print `torch.__version__`, `torch.version.cuda`, `nvidia-smi`, pip-resolved versions
  - [ ] download `libero_spatial` HDF5 files from `yifengzhu-hf/LIBERO-datasets` with
    `huggingface_hub.snapshot_download(repo_type="dataset", allow_patterns="libero_spatial/*")`
  - [ ] `make_env("libero_spatial", 0)`, reset, render agentview: expect (128,128,3), std > 5
  - [ ] print `env.env.control_freq` (expected 20) and per-demo lengths (min/median/max over 500)
  - [ ] time 500 env steps with rendering (steps/s) and 500 re-render frames of one demo at
    5 views (frames/s)
  - [ ] build ACT and DP from config with 128×128 inputs; time 200 training steps at batch 32
    on a dummy batch (it/s)
  - [ ] write all numbers to `env.json`
- Check: `env.json` has all fields; render works with `MUJOCO_GL=egl`.
- If it fails: EGL fails → `MUJOCO_GL=osmesa` (slower, CPU); torch/driver mismatch →
  `pip install "lerobot[libero]==0.7.1" --no-deps` + install missing deps except torch; still
  failing → stop and ask.
- Report back: the measured horizon (max demo length × 1.2, rounded up to 10) and timings; the
  agent updates the Training budget table below before T7.

### T4 Camera geometry (who: agent, 2 h, runs on: Pi)
- Goal: exact, tested viewpoint math.
- Files: Create `viewshift/camera.py`, `tests/test_camera.py`.
- Interfaces (Produces):
  - `@dataclass(frozen=True) class ViewSpec: name: str; d_azimuth_deg: float; d_elevation_deg: float`
  - `look_at_point(pos: np.ndarray, quat_wxyz: np.ndarray, plane_z: float) -> np.ndarray` —
    intersection of the camera's optical axis (MuJoCo cameras look along local −z) with the
    plane z = plane_z.
  - `orbit_pose(pos, quat_wxyz, target, d_az_deg, d_el_deg) -> tuple[np.ndarray, np.ndarray]` —
    rotate the camera about the vertical axis through `target` by `d_az`, then about the
    horizontal axis perpendicular to the camera-target direction by `d_el` (positive = higher);
    the orientation gets the same rotations, so the camera keeps pointing at `target` with no
    added roll.
  - Constants: `TRAIN1 = [V(0,0)]`, `TRAIN3 = [V(0,0), V(-40,0), V(40,0)]`,
    `TRAIN5 = TRAIN3 + [V(-20,0), V(20,0)]`,
    `TEST12 = [V(0,0)] + [V(a,0) for a in (-60,-50,-30,-10,10,30,50,60)] + [V(0,15), V(-30,15), V(30,15)]`,
    each named like `az+30_el+0`. Test views never coincide with TRAIN5 except `az+0_el+0`.
- Tests:
  - `test_zero_shift_identity`: d_az = d_el = 0 returns pos, quat within 1e-9.
  - `test_distance_preserved`: |pos − target| unchanged within 1e-9 for 20 random shifts.
  - `test_still_points_at_target`: angle between camera −z axis and (target − pos) < 1e-6 rad.
  - `test_azimuth_90`: base pos (1,0,z_t) relative to target → (0,1,z_t) for +90.
  - `test_elevation_positive_raises_camera`: z increases for d_el = +15.
  - `test_no_roll`: camera x-axis stays horizontal (|x_z| < 1e-9) when the base x-axis is
    horizontal.
  - `test_view_sets_disjoint`: TEST12 ∩ TRAIN5 = {az+0_el+0}; names unique.
- Steps: [ ] tests / [ ] FAIL / [ ] implement with scipy.spatial.transform.Rotation (note
  MuJoCo wxyz vs scipy xyzw) / [ ] PASS / [ ] commit.
- Check: all tests pass.

### T5 Demo re-rendering (who: agent, 3 h, runs on: Pi code + Kaggle GPU check)
- Goal: render any LIBERO demo from any ViewSpec, frame-exact.
- Files: Create `viewshift/images.py`, `viewshift/render.py`, `tests/test_images.py`,
  `tests/test_render.py` (sim tests marked `sim`).
- Interfaces:
  - `to_policy_image(raw: np.ndarray) -> np.ndarray` (uint8 HWC RGB, upright). Convention: flip
    both axes (`raw[::-1, ::-1]`) if T5's sim check shows robosuite output upside-down; the test
    pins whichever is upright by comparing with a reference frame from the HDF5's
    `obs/agentview_rgb` after the same flip LIBERO uses.
  - `apply_view(env, view: ViewSpec, base_pose: tuple, target: np.ndarray) -> None` — sets
    `env.sim.model.cam_pos/cam_quat` of camera `agentview` via `CameraMover.set_camera_pose` or
    direct model write, then `env.sim.forward()`.
  - `rerender_demo(h5: h5py.File, demo_key: str, views: list[ViewSpec], size: int = 128) ->
    dict` with keys `front:<view.name>` → uint8 (T,128,128,3), `wrist` → (T,128,128,3),
    `state` → float32 (T,8), `action` → float32 (T,7), `task` → str (from the file's
    language instruction).
  - State = `concat(eef_pos(3), axis_angle(eef_quat)(3), gripper_qpos(2))`, computed from the
    replayed observation (same function used in eval: `libero_io.obs_to_state(obs)`).
- Tests:
  - `test_to_policy_image_shape_dtype` (non-sim): (128,128,3) uint8 in/out, applies the pinned
    flip.
  - `test_state_from_obs` (non-sim): fixed fake obs → known 8-vector (quat (1,0,0,0) →
    axis-angle zeros).
  - `test_rerender_base_view_matches_recorded` (sim): base-view re-render of demo_0 frame 10 vs
    the HDF5's recorded agentview frame: mean abs diff < 3 (same renderer, size 128).
  - `test_state_playback_exact` (sim): after `set_state_from_flattened(states[t])`,
    `get_state().flatten()` equals `states[t]` (atol 1e-8) for t in {0, 50, T−1}.
  - `test_shifted_view_differs` (sim): az+30 frame vs base frame mean abs diff > 5.
- Steps: [ ] non-sim tests FAIL→implement→PASS on Pi / [ ] sim tests in a Kaggle GPU session
  (`pytest -m sim`), save output to `results/05_render_check/` / [ ] commit.
- Check: all tests pass on Kaggle; a 3×3 PNG grid (base, az±30, az±60, el+15, …) saved.
- If it fails: recorded agentview frames absent in the HDF5 → drop that test, keep the others.

### T6 Viewpoint preview and dataset building (who: agent + him, 3 h, runs on: Kaggle GPU)
- Goal: approved test viewpoints and three rendered LeRobot datasets.
- Files: Create `viewshift/build_dataset.py`, `tests/test_build_dataset.py`,
  `notebooks/10_render.ipynb`.
- Interfaces:
  - CLI `python -m viewshift.build_dataset --suite libero_spatial --views TRAIN5 --out <dir>
    [--preview]`. Writes `LeRobotDataset.create(repo_id=f"local/libero_spatial_{views}",
    fps=<control_freq from T3>, root=out, features=FEATURES, use_videos=True)`, where
    `FEATURES = {"observation.images.front": video (128,128,3), "observation.images.wrist":
    video (128,128,3), "observation.state": float32 (8,), "action": float32 (7,)}`.
    **Each view is a separate episode** (same actions/state, different front images), so
    multi-view datasets have K × 500 episodes. Calls `finalize()`.
  - Writes `<out>/episode_index.csv`: episode_index, demo_key, task_id, view_name, length.
  - `--preview`: renders the first frame of task 0 from all TEST12 views into one PNG.
- Tests (non-sim, with a synthetic 2-demo HDF5 fixture of 15 and 30 frames):
  - `test_one_episode_per_view`: TRAIN3 on 2 demos → 6 episodes, lengths [15,15,15,30,30,30].
  - `test_chunk_guard`: `check_chunk_fits(min_len=15, chunk_size=20)` raises ValueError.
  - `test_features_schema`: FEATURES keys and shapes exactly as above.
- Steps: [ ] tests FAIL→implement→PASS / [ ] run `--preview` on Kaggle; download the PNG /
  [ ] **stop: show him the preview grid; he approves TEST12 or names views to replace**
  (e.g. a view blocked by scene walls → reduce that azimuth by 5° steps) / [ ] build TRAIN1,
  TRAIN3, TRAIN5 in one GPU run; keep as notebook output / [ ] record counts and wall time in
  `results/10_render/RUN.md`.
- Check: episode counts 500 / 1,500 / 2,500; `LeRobotDataset(root=...)` loads each and returns a
  frame with the four features.
- If it fails: rendering 3,000 demo-views exceeds one session → split by task id across two
  runs and merge with `lerobot.datasets.aggregate` (check its API at v0.7.1 first).

### T7 Training wrapper and baseline A1 (who: agent, 1 h code + one Kaggle run, runs on: Pi + Kaggle GPU)
- Goal: reproducible training for every arm; the single-view ACT baseline trained.
- Files: Create `viewshift/arms.py`, `configs/arms.yaml`, `viewshift/train.py`,
  `tests/test_arms.py`, `notebooks/20_train.ipynb`.
- Interfaces:
  - `ARMS: dict[str, Arm]`, `@dataclass Arm: name, policy ("act"|"diffusion"), dataset
    ("TRAIN1"|"TRAIN3"|"TRAIN5"), cameras (tuple, default ("front","wrist")), augment (bool),
    pretrained_encoder (str | None), overrides (dict)`.
  - Arms: A1 act/TRAIN1; A2 act/TRAIN1/augment; A3 act/TRAIN3; A4 act/TRAIN5; A5 act/TRAIN5/
    pretrained_encoder="xview"; A6 = best of A4/A5 with cameras ("front",); D1 diffusion/TRAIN1;
    D2 diffusion/TRAIN5 (+ xview if A5 beats A4 on pooled held-out success).
  - `build_train_cmd(arm: Arm, data_root: Path, out: Path, steps: int, batch: int) -> list[str]`
    returns the `lerobot-train` argv: `--policy.type`, `--dataset.repo_id`, `--dataset.root`,
    `--steps`, `--batch_size`, `--save_freq=10000`, `--output_dir`, `--seed=1000`, plus overrides.
  - ACT overrides (all ACT arms): `--policy.chunk_size=50 --policy.n_action_steps=50`.
    DP overrides: `--policy.noise_scheduler_type=DDIM --policy.num_inference_steps=10`.
  - Augment: `--dataset.image_transforms.enable=true` plus affine
    `degrees=(-15,15), translate=(0.1,0.1)` (pass via the config JSON the wrapper writes if the
    CLI cannot express nested kwargs).
  - Cameras ("front",): wrapper drops the wrist feature (check how v0.7.1 selects input
    features; if not possible by flag, build a front-only copy of TRAIN5 in T6's CLI with
    `--no-wrist`).
  - `python -m viewshift.train --arm A1 --data <dir> --out <dir> [--resume]`.
- Tests: `test_arms_yaml_matches_code`; `test_cmd_a1` (exact argv list for A1 with steps=60000,
  batch=32); `test_equal_compute` (all ACT arms share steps and batch); `test_resume_flag`.
- Steps: [ ] tests FAIL→implement→PASS / [ ] 500-step Kaggle smoke run of A1, read loss
  decreasing / [ ] full A1 run (steps and batch from Training budget) with Save & Run All /
  [ ] if interrupted, resume once and check step continuity (failure mode 5) / [ ] download
  logs + final checkpoint (if < 50 MB, else keep on Kaggle) to `results/20_train_A1/`.
- Check: training loss at end < loss at step 1,000; checkpoint loads with `ACTPolicy.from_pretrained`.

### T8 Evaluation harness (who: agent, 3 h, runs on: Pi code + Kaggle CPU)
- Goal: closed-loop success for one checkpoint over views × tasks × init states.
- Files: Create `viewshift/evaluate.py`, `viewshift/stats.py`, `tests/test_stats.py`,
  `tests/test_evaluate.py`, `notebooks/30_eval.ipynb`.
- Interfaces:
  - `run_episode(env, policy, view, init_state, horizon, settle_steps=10, record_frames=False)
    -> dict(success: bool, steps: int, frames: list | None)`. Order per episode: `env.reset()`
    → `env.set_init_state(init)` → `apply_view(...)` → 10 settle steps with action
    `[0,0,0,0,0,0,-1]` → policy loop until `done` or horizon. Images go through
    `to_policy_image`; state through `obs_to_state`. Pre/post-processing mirrors
    `scripts/lerobot_eval.py` v0.7.1 (read it first).
  - CLI `python -m viewshift.evaluate --ckpt <dir> --views TEST12 --tasks 0-9 --inits 0-9
    --seed 0 --out <dir>/episodes.jsonl [--record task=0,init=0]`. One JSON line per episode:
    `{arm, view, d_az, d_el, task_id, init_id, seed, success, steps}`. Resumable: skips
    episodes already in the file.
  - `wilson(successes: int, n: int, z=1.96) -> tuple[float, float]`;
    `pooled(episodes, views) -> (rate, lo, hi)`; `paired_bootstrap_diff(a, b, n_boot=10000,
    seed=0) -> (mean_diff, lo, hi)` paired by (view, task, init).
- Tests: `test_wilson_9_of_10` (≈ (0.596, 0.982), atol 0.005); `test_wilson_0_and_n` bounds in
  [0,1]; `test_bootstrap_identical_zero` (diff 0, CI contains 0); `test_jsonl_resume` skips
  done episodes; sim tests: `test_view_survives_reset` (failure mode 2) and
  `test_eval_image_matches_render_path` (failure mode 1).
- Steps: [ ] non-sim tests FAIL→implement→PASS / [ ] sim tests on Kaggle / [ ] evaluate A1 on
  `az+0_el+0` only (100 episodes) on Kaggle CPU; time per episode.
- Check: A1 base-view success ≥ 70%. **Stop condition:** if A1 < 70%, try chunk_size 20 and 100
  (one run each); if still < 70%, stop and ask him before training other arms.

### T9 Cross-view contrastive pre-training (who: agent, 2 h code + one Kaggle run)
- Goal: a resnet18 encoder pre-trained so the same moment seen from different cameras maps close.
- Files: Create `viewshift/pretrain.py`, `viewshift/backbone.py`, `tests/test_pretrain.py`,
  `tests/test_backbone.py`, `notebooks/40_pretrain.ipynb`.
- Interfaces:
  - `pair_sampler(index_csv, stride=5) -> list[tuple[int,int]]` pairs of frame indices with the
    same (demo_key, frame) and different views from TRAIN5.
  - `info_nce(z1, z2, temperature=0.1) -> Tensor` (symmetric, cosine similarity).
  - Model: torchvision resnet18 (ImageNet init) up to global pool → MLP 512→512→128.
    Batch 256 pairs, AdamW lr 3e-4, wd 1e-4, augment = color jitter only (no crops/flips: keep
    geometry), up to 30 epochs or 3 h, whichever first. Saves `encoder_resnet18.pt` (backbone
    only, no fc/MLP).
  - `load_encoder_into_act(policy, path) -> int` loads into `policy.model.backbone`, returns
    matched key count; `load_encoder_into_diffusion(policy, path) -> int` maps resnet names to
    `diffusion.rgb_encoder.backbone` (Sequential indices). Both raise if any backbone key is
    unmatched.
- Tests: `test_info_nce_perfect_pairs_low` (identical z → loss < loss of random z);
  `test_pairs_same_moment_different_view`; `test_load_act_all_keys` (fresh resnet18 state →
  all ACT backbone keys matched, weights equal after load); same for diffusion.
- Steps: [ ] tests / [ ] implement / [ ] PASS / [ ] Kaggle run, log loss per epoch and a
  retrieval metric (top-1 cross-view retrieval on 1,000 held-out pairs) / [ ] save encoder as
  notebook output.
- Check: retrieval top-1 at end > 2× the ImageNet-init encoder's top-1 on the same pairs.

### T10 Train and evaluate all arms (who: agent, mostly waiting, runs on: Kaggle GPU + CPU)
- Goal: every arm trained once and evaluated on TEST12.
- Steps (one GPU run per arm, eval in CPU sessions while the next trains):
  - [ ] A4 (TRAIN5) → eval / [ ] A2 (augment) → eval / [ ] A5 (xview) → eval /
    [ ] A3 (TRAIN3) → eval / [ ] A6 (best of A4/A5, front only) → eval / [ ] D1 → eval /
    [ ] D2 → eval
  - [ ] each: 12 views × 10 tasks × 10 inits = 1,200 episodes, seed 0; `RUN.md` per run
  - [ ] before each GPU run: check remaining quota against the approved budget
- Check: `results/30_eval_<arm>/episodes.jsonl` has 1,200 lines per finished arm.
- Cut order if budget runs short: D2, D1, A6, A3 (keep A1, A2, A4, A5).
- Optional if budget remains: retrain A1 and the best arm with seeds 1001, 1002.

### T11 Report and plot (who: agent, 2 h, runs on: Pi)
- Files: Create `viewshift/report.py`, `tests/test_report.py`.
- Interfaces: `python -m viewshift.report --results results/ --out docs/figures/` writes
  `main_table.md`, `shift_plot.png`, `summary.json`; `--check README.md` recomputes and compares.
- Main table columns: Arm | Policy | Train views | Encoder init | Base view (az 0) |
  Held-out interpolation (az ±10, ±30) | Extrapolation (az ±50, ±60) | Elevation +15 (3 views) |
  All held-out (11 views). Cells: success % with Wilson 95% CI. Plus one line per fix: paired
  bootstrap difference vs A1 on all held-out views.
- Plot: x = |Δazimuth| (0,10,30,50,60), y = success %, one line per arm, whiskers = Wilson CI
  (pooling ± views), elevation views as separate markers.
- Tests: `test_table_from_fixture` (synthetic episodes → exact cells); `test_check_detects_edit`
  (changed README cell → exit 1).
- Check: tables and plot generated from real results; `--check` exits 0.

### T12 ONNX export (who: agent, 3 h, runs on: Pi)
- Files: Create `viewshift/export_onnx.py`, `tests/test_export.py`.
- Interfaces: `ActInference(nn.Module)`: inputs `front (1,3,128,128) float32`, `wrist`,
  `state (1,8)` already normalized → `actions (1,50,7)` normalized, VAE disabled at inference;
  `DiffusionInference` split into `encoder.onnx` and `denoiser.onnx` (one DDIM step; the loop of
  10 steps runs in numpy). Normalization stats exported to `norm.json`; `numpy_pre/post`
  reproduce the checkpoint's processors. `export(ckpt, out_dir, opset=18)`;
  `parity(ckpt, out_dir, n=32) -> float` max abs diff (PyTorch vs ONNX Runtime, same inputs).
- Tests: `test_parity_random_act` (randomly initialized small ACT → parity < 1e-4);
  `test_norm_roundtrip`; `test_onnx_input_names`.
- Check: parity < 1e-4 for the best arm's checkpoint (downloaded or pulled from Kaggle).
- If it fails: an op unsupported at opset 18 → try opset 20; ACT export fails → export
  encoder + transformer, keep the action head in PyTorch and say so in the README.

### T13 INT8 search and Pi latency (who: agent, 4 h, runs on: Pi + Kaggle CPU)
- Files: Create `viewshift/quantize.py`, `viewshift/bench.py`, `tests/test_quantize.py`,
  `tests/test_bench.py`.
- Interfaces:
  - `node_groups(model_path) -> dict[str, list[str]]`: Conv/MatMul/Gemm node names grouped by
    resnet stage (stem, layer1–4) and transformer block (enc0–3, dec0, head) → ~11 genes.
  - `quantize(model_path, out_path, fp32_groups: set[str], calib_frames: np.ndarray)` with
    `onnxruntime.quantization.quantize_static`, QDQ, per-channel, 256 calibration frames from
    the training set, `nodes_to_exclude` = nodes in `fp32_groups`.
  - `bench(model_path, threads: int, warmup=50, runs=500) -> dict(p50_ms, p99_ms)`.
  - Search: Optuna `NSGAIIISampler`, 60 trials, objectives (minimize) action-chunk MSE vs FP32 on
    512 held-out frames, Pi p50 latency at 1 thread. Output `results/edge/pareto.json`.
  - Closed-loop: FP32, full INT8 and the knee point, each on views {az 0, ±30, ±50} × 10 tasks
    × 10 inits (500 episodes) on Kaggle CPU via `evaluate.py --onnx <dir>`.
- Tests: `test_groups_cover_all_quantizable_nodes`; `test_all_fp32_equals_original` (outputs
  equal within 1e-6); `test_bench_returns_ordered` (p50 ≤ p99).
- Edge table: Model | Precision | Size (MB) | Pi p50 / p99 ms, 1 thread | 4 threads | Max
  replanning rate (1000 / p99, Hz) | Success on 5 views (%, CI).
- Check: table generated from `results/edge/*.json`; Pi benchmarks run with no other heavy job
  (check `uptime` load < 1.5 first).

### T14 Optional: LIBERO-Plus camera check (who: agent, 2 h, runs on: Kaggle CPU)
- Only if budget and time remain. In a notebook: clone LIBERO-Plus, install per its README
  (replaces LIBERO), download its assets, select camera-category tasks of `libero_spatial` from
  `task_classification.json`, evaluate A1 and the best arm. Nothing from LIBERO-Plus enters the
  repo except our episode results; the README links the repo and notes it has no licence file.
- If install conflicts with `hf-libero` or LeRobot: drop T14 and say so.

### T15 README, demo, release (who: agent + him, 3 h, runs on: Pi)
- Files: `README.md`, `viewshift/demo.py`, `docs/figures/demo.gif` (< 10 MB).
- Demo: `evaluate.py --record` frames for task 0, init 0 at views az 0, az +30, az +50 for A1
  and the best arm → 2×3 GIF at 10 fps, 128 px tiles, labels "single-view" / "<best arm>".
- Steps: [ ] README per outline below, tables pasted from `report.py` output / [ ] `report
  --check README.md` exits 0 / [ ] CI green / [ ] **stop: he approves the README wording** /
  [ ] tag `v1.0`, push.
- Then (who: him approves): draft the entry for his project record, using only numbers from
  `results/`.

## Training budget

Superseded on 2026-12-24 by measured values in `docs/budget.md`. Original estimates:

| Run | Steps × batch | Est. time (T4) | Sessions | GPU h |
|---|---|---|---|---|
| T3 smoke | — | 1 h | 1 | 1 |
| T6 render (3,000 demo-views ≈ 3,000 × ~120 frames + wrist) | — | 2–4 h | 1–2 | 3 |
| ACT arm (A1–A6) | 60,000 × 32 | ~3 h (estimate) | 1 | 3 each → 18 |
| DP arm (D1, D2) | 60,000 × 32 | ~4 h (estimate) | 1 | 4 each → 8 |
| T9 pre-training | ≤ 30 epochs | ≤ 3 h | 1 | 3 |
| **Total** | | | | **≈ 33 GPU h** |

Evaluations run in CPU sessions (no GPU quota): 1,200 episodes per arm; at an estimated 3–5 s
per episode that is 1–2 h per arm. If T3 shows ACT at 60k × 32 exceeds 6 h, reduce to 40k steps
for **all** ACT arms (equal compute). Over the approved budget → cut in the T10 order and ask.
This likely spans two Kaggle quota weeks.

## Evaluation protocol

- **Success:** LIBERO's `done` signal (task predicate satisfied) within the horizon (from T3).
- **Episodes:** per arm, 12 views × 10 tasks × init states 0–9 = 1,200; seed 0. Same episodes
  for every arm (paired comparisons).
- **Intervals:** Wilson 95% per cell; pooled cells pool episodes across their views. Arm-vs-A1
  differences: paired bootstrap (10,000 resamples over (view, task, init) units), 95% CI.
- **Headline metric:** success on the 9 clear held-out views pooled (900 episodes); the two
  occluded views (az-50, az-60) are reported as their own group (200 episodes). Changed
  2026-12-24 after the preview, see `docs/decisions.md`.
- **Seeds:** one training seed per arm (stated in the README as a limit); optional extra seeds
  for A1 and the best arm.
- **Edge:** latency on the Pi 5 at 1 and 4 threads, 50 warmup + 500 timed runs, batch 1;
  success of quantized models on 5 views (500 episodes).

## README and demo

Outline: 1) one-paragraph summary with the headline number next to A1; 2) question and why
(viewpoint shift breaks visuomotor policies; cite LIBERO-Plus and MINERVA); 3) setup (suite,
re-rendering from stored states, view grid figure, arms table); 4) results (main table,
shift plot, bootstrap differences); 5) edge (export, INT8 search Pareto plot, edge table);
6) limits: simulation only, one suite, one training seed, success and Pi latency measured
separately (simulation on Kaggle CPU), no physical robot; 7) reproduce (notebooks, commands,
commit hashes from `results/*/RUN.md`); 8) attribution: LIBERO (MIT, data CC BY 4.0), LeRobot
(Apache-2.0). Wording: "a simulation study"; never "deployed", "production" or company
experience.

## Risks and stop conditions

| Risk | Early sign | Fallback / action |
|---|---|---|
| EGL rendering fails on Kaggle | T3 render error | osmesa; if too slow (> 4 h render), ask |
| Torch/driver mismatch on Kaggle | T3 CUDA error | keep preinstalled torch, `--no-deps` install; else ask |
| A1 base-view success < 70% | T8 | chunk 20 / 100 once each; then **stop and ask** |
| Re-render doesn't match recorded frames | T5 sim test | check flip convention and camera intrinsics (fovy); if unresolved, **ask** |
| A test view is occluded | T6 preview | he picks a replacement angle |
| Multi-view or xview gives no gain | T10 | report it; that is a result, not a failure |
| GPU budget exceeded | quota page before each run | cut per T10 order; **ask** before going over |
| ONNX export or INT8 breaks ACT | T12/T13 parity, MSE | partial export as in T12; report FP32-only edge numbers if INT8 fails |
| LIBERO-Plus install conflicts | T14 | drop T14 |

The coding agent stops and asks him when: a stop condition above triggers; a fallback also
fails; a change to arms, views, suite, steps, or the cut order is needed; any account, terms or
visibility action is needed.

## Sources

- [LeRobot 0.7.1 on PyPI](https://pypi.org/project/lerobot/0.7.1/): version, Python ≥3.12, deps and extras
- [LeRobot v0.7.1 source](https://github.com/huggingface/lerobot/tree/v0.7.1): ACT/DP/train configs, dataset writer API, image transforms, backbone attributes
- [LeRobot LIBERO docs](https://huggingface.co/docs/lerobot/libero): obs/action format, eval protocol, Wilson CI
- [LeRobot installation docs](https://huggingface.co/docs/lerobot/installation): Python ≥3.12
- [LeRobot SmolVLA docs](https://huggingface.co/docs/lerobot/smolvla): 450M params, ~4 h / 20k steps on A100
- [LeRobot issue #3146](https://github.com/huggingface/lerobot/issues/3146): no built-in ONNX export; SmolVLA ARM64 CPU latency report
- [LIBERO repo](https://github.com/Lifelong-Robot-Learning/LIBERO) and [create_dataset.py](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/scripts/create_dataset.py): HDF5 states replay, licences
- [hf-libero](https://pypi.org/project/hf-libero/) / [huggingface/LIBERO](https://github.com/huggingface/LIBERO): pins, env wrapper
- [LIBERO datasets on HF](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets): demo files
- [robosuite v1.4.0 camera_utils](https://github.com/ARISE-Initiative/robosuite/blob/v1.4.0/robosuite/utils/camera_utils.py): CameraMover
- [LIBERO-Plus paper](https://arxiv.org/abs/2510.13626) and [repo](https://github.com/sylvestf/LIBERO-plus): camera fragility, leaderboard, no licence file
- [MINERVA](https://arxiv.org/html/2609.03715v1): small-policy LIBERO and LIBERO-Plus camera numbers
- PyPI JSON for torch, torchvision, onnx, onnxruntime, numpy, h5py, matplotlib, mujoco, optuna, pytest: aarch64 cp313 wheels
