# ViewShift-Policy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A public, reproducible simulation study measuring how much image augmentation, multi-view
training and cross-view contrastive pre-training recover the success that small ACT / Diffusion
Policy manipulation policies lose under unseen camera viewpoints on LIBERO-Spatial, plus an INT8
ONNX version of the best policy timed on a Raspberry Pi 5.

**Architecture:** A small Python package `viewshift` holds all logic (camera math, re-rendering,
dataset building, training wrapper, evaluation, statistics, export, quantization, report). Kaggle
notebooks are thin: they clone the repo at a pinned commit and call `python -m viewshift.<module>`.
Every reported number is recomputed from `results/` by `viewshift.report`.

**Tech Stack:** Python 3.13 (Pi) / Kaggle Python, LeRobot 0.7.1 (ACT, Diffusion Policy, LeRobotDataset
v3.0), hf-libero 0.1.6 (robosuite 1.4.0, MuJoCo < 3.4), torch 2.14.0 (Pi), ONNX 1.24.0, ONNX Runtime
1.32.0, Optuna 5.1.0, h5py, matplotlib, pytest 9.2.0, ruff, GitHub Actions.

**Spec:** `docs/spec.md` (read it whole; section and task numbers T1–T15 below refer to it).
Decisions: `docs/decisions.md`.

## Global Constraints

- Python 3.13 on the Pi, Kaggle's Python on Kaggle; `lerobot==0.7.1` everywhere; torch 2.14.0 + torchvision 0.29.0 on the Pi.
- Headless only: `MUJOCO_GL=egl` on Kaggle; no display anywhere.
- Suite `libero_spatial` only; images 128×128 RGB uint8 for every camera, train and eval.
- Training: same `steps` and `batch_size` for all arms of one policy type; seed 1000 unless a seed sweep is run.
- One Kaggle run ≤ 11 h. Evaluations in CPU-only sessions.
- Data: LIBERO demos CC BY 4.0 → attribute in README; never commit HDF5 files, rendered datasets or LIBERO-Plus files; checkpoints over 50 MB stay on Kaggle (private Kaggle datasets).
- No employer, company or posting name anywhere in the repo.
- README describes "a simulation study of viewpoint robustness for small robot manipulation policies (LIBERO, MuJoCo); not deployed on a physical robot". Every number comes from `results/`.
- Push to `main` after each finished task; never force-push.
- Sim-dependent tests carry `@pytest.mark.sim` and run only on Kaggle (`pytest -m sim`); everything else runs on the Pi and in CI (`pytest -m "not sim"`).

## Review Focus

1. **Train/eval image pipeline mismatch** (flip, channel order, resize) → every arm collapses at test time. Pinned by `test_eval_image_matches_render_path` in Task 7 and `test_to_policy_image_flip` in Task 4.
2. **Camera pose lost on reset / init-state load** → "shifted" evals silently use the base view. Pinned by `test_view_survives_reset` in Task 7.
3. **Re-render by action replay drifts** → training frames don't match states. Pinned by `test_state_playback_exact` in Task 4.
4. **Episode shorter than chunk/horizon** → crashes or silent padding. Pinned by `test_chunk_guard` in Task 5.
5. **Kaggle resume loses step count or optimizer state** → arms get unequal compute. Pinned by the resume check in Task 6 and `test_resume_flag`.
6. **Evaluation interrupted mid-run** → duplicated or missing episodes skew rates. Pinned by `test_jsonl_resume` in Task 7.

---

### Task 1: Package skeleton, Pi environment, CI (spec T1)

**Files:**
- Create: `pyproject.toml`, `viewshift/__init__.py`, `tests/test_env.py`, `.github/workflows/ci.yml`, `LICENSE` (MIT, "Muthu Sai Charan Venkata Raman", 2026)
- Modify: `.gitignore` (already exists; keep)

**Interfaces:**
- Produces: extras `pi`, `kaggle`, `dev`; pytest marker `sim`; `viewshift.__version__ = "0.1.0"`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_env.py
from importlib.metadata import version

def test_imports():
    import torch, onnxruntime, optuna  # noqa: F401
    from lerobot.policies.act.modeling_act import ACTPolicy  # noqa: F401
    assert version("lerobot") == "0.7.1"
    import viewshift
    assert viewshift.__version__ == "0.1.0"
```

- [ ] **Step 2: Run it, expect FAIL** — `python3 -m pytest tests/test_env.py -v` → ModuleNotFoundError.
- [ ] **Step 3: Write `pyproject.toml`** — setuptools; `requires-python = ">=3.12"`; core deps `numpy==2.5.0, h5py==3.16.0, scipy==<newest with aarch64 cp313 wheel, check PyPI JSON>, matplotlib==3.11.2`; `pi = ["lerobot==0.7.1", "onnx==1.24.0", "onnxruntime==1.32.0", "optuna==5.1.0"]`; `kaggle = ["lerobot[libero]==0.7.1", "onnx==1.24.0", "onnxruntime==1.32.0", "optuna==5.1.0"]`; `dev = ["pytest==9.2.0", "ruff"]`; `[tool.pytest.ini_options] markers = ["sim: needs MuJoCo + LIBERO rendering (Kaggle only)"]`.
- [ ] **Step 4: Create the venv per spec Environment** (`python3 -m venv .venv`; torch==2.14.0 torchvision==0.29.0; `pip install -e ".[pi,dev]"`), then run the test → PASS.
- [ ] **Step 5: Write `ci.yml`** — ubuntu-latest, Python 3.12, `pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu`, `pip install -e ".[pi,dev]"`, `ruff check .`, `pytest -m "not sim" -v`.
- [ ] **Step 6: Commit and push; verify** — `gh run list --limit 1` → `completed success`.

### Task 2: Kaggle readiness (spec T2, who: him) — DONE in preconditions

- [x] Phone-verified (Kaggle settings, 2026-12-24); weekly GPU quota 30 h (3:02 used); repo public.

### Task 3: Kaggle smoke test, LIBERO I/O helpers and timing (spec T3)

**Files:**
- Create: `viewshift/libero_io.py`, `tests/test_libero_io.py`, `notebooks/00_smoke.ipynb`, `viewshift/smoke.py`, `results/00_smoke/RUN.md`, `results/00_smoke/env.json`

**Interfaces:**
- Produces:
  - `make_env(suite: str, task_id: int, size: int = 128) -> OffScreenRenderEnv`
  - `get_init_states(suite: str, task_id: int) -> np.ndarray`
  - `demo_files(suite: str, root: Path) -> list[Path]` (sorted; task_id = index)
  - `obs_to_state(obs: dict) -> np.ndarray` float32 (8,) = `concat(robot0_eef_pos, quat2axisangle(robot0_eef_quat), robot0_gripper_qpos)`
  - `download_demos(suite: str, root: Path) -> Path` via `huggingface_hub.snapshot_download(repo_id="yifengzhu-hf/LIBERO-datasets", repo_type="dataset", allow_patterns=f"{suite}/*", local_dir=root)`
  - `python -m viewshift.smoke --out <dir>` writes `env.json` with keys `torch, cuda, gpu, lerobot, mujoco, robosuite, control_freq, demo_len_min, demo_len_median, demo_len_max, horizon, env_steps_per_s, render_frames_per_s, act_it_per_s_b32, dp_it_per_s_b32`.

- [ ] **Step 1: Failing non-sim tests**

```python
# tests/test_libero_io.py
import numpy as np
from viewshift.libero_io import obs_to_state, horizon_from_lengths

def test_obs_to_state_identity_quat():
    obs = {"robot0_eef_pos": np.array([0.1, 0.2, 0.3]),
           "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),  # robosuite xyzw identity
           "robot0_gripper_qpos": np.array([0.04, -0.04])}
    s = obs_to_state(obs)
    assert s.dtype == np.float32 and s.shape == (8,)
    np.testing.assert_allclose(s, [0.1, 0.2, 0.3, 0, 0, 0, 0.04, -0.04], atol=1e-6)

def test_horizon_rounding():
    assert horizon_from_lengths([90, 120, 183]) == 220  # ceil(183*1.2 / 10) * 10
```

(Check robosuite 1.4.0's quaternion order in `robosuite/utils/transform_utils.py` before writing the body; `quat2axisangle` there takes xyzw.)

- [ ] **Step 2: Run → FAIL.** **Step 3: Implement** `obs_to_state`, `horizon_from_lengths(lengths: list[int]) -> int`, and the env/demo helpers (env helpers import `libero` lazily so the Pi tests don't need it). **Step 4: Run → PASS.** Commit, push.
- [ ] **Step 5: Notebook `viewshift-policy-00-smoke`** (private, T4 GPU, internet on). Cells: clone at commit, `pip install -e ".[kaggle]"` (do not reinstall torch if the preinstalled one satisfies `>=2.7,<2.16`), `%env MUJOCO_GL=egl`, `!python -m viewshift.smoke --out /kaggle/working/00_smoke`. Run interactively.
- [ ] **Step 6: Expected:** `env.json` complete; render shape (128,128,3) with std > 5; `control_freq` printed (spec expects 20). Fallbacks per spec T3 (osmesa; `--no-deps`).
- [ ] **Step 7:** Download `env.json` + log into `results/00_smoke/`, write `RUN.md` (version URL, commit, config). Replace the spec's Training budget estimates in `docs/budget.md` with measured numbers (steps reduced to 40k for all ACT arms if 60k × 32 > 6 h). Commit, push.

### Task 4: Camera geometry, image convention, demo re-rendering (spec T4 + T5)

**Files:**
- Create: `viewshift/camera.py`, `viewshift/images.py`, `viewshift/render.py`, `tests/test_camera.py`, `tests/test_images.py`, `tests/test_render.py`

**Interfaces:**
- Consumes: `make_env`, `obs_to_state`, `demo_files` (Task 3).
- Produces:
  - `ViewSpec(name: str, d_azimuth_deg: float, d_elevation_deg: float)` (frozen dataclass); `V(az, el) -> ViewSpec` named `f"az{az:+d}_el{el:+d}"`.
  - `look_at_point(pos, quat_wxyz, plane_z) -> np.ndarray`; `orbit_pose(pos, quat_wxyz, target, d_az_deg, d_el_deg) -> tuple[np.ndarray, np.ndarray]`.
  - `TRAIN1, TRAIN3, TRAIN5, TEST12: list[ViewSpec]` exactly as spec T4; `VIEW_SETS: dict[str, list[ViewSpec]]`.
  - `to_policy_image(raw: np.ndarray) -> np.ndarray` (uint8 HWC, upright).
  - `apply_view(env, view: ViewSpec, base_pose: tuple[np.ndarray, np.ndarray], target: np.ndarray) -> None` (camera `agentview`; writes `env.sim.model.cam_pos/cam_quat`, then `env.sim.forward()`).
  - `base_camera(env) -> tuple[pos, quat_wxyz, target]` (target = `look_at_point` with plane_z = table top height from the env's table body).
  - `rerender_demo(h5, demo_key, views, size=128) -> dict` keys `front:<view.name>`, `wrist`, `state`, `action`, `task`.

- [ ] **Step 1: Failing camera tests** (all seven from spec T4), e.g.:

```python
def test_azimuth_90():
    target = np.array([0.0, 0.0, 0.8])
    pos = np.array([1.0, 0.0, 0.8]); quat = look_quat(pos, target)  # helper in test: wxyz looking at target, no roll
    p2, q2 = orbit_pose(pos, quat, target, 90.0, 0.0)
    np.testing.assert_allclose(p2, [0.0, 1.0, 0.8], atol=1e-9)

def test_still_points_at_target():  # 20 random (az, el) in [-60,60] x [-20,20]
    ...  # angle(camera -z axis from q2, target - p2) < 1e-6

def test_view_sets_disjoint():
    assert {v.name for v in TEST12} & {v.name for v in TRAIN5} == {"az+0_el+0"}
    assert len({v.name for v in TEST12}) == 12
```

plus `test_zero_shift_identity`, `test_distance_preserved`, `test_elevation_positive_raises_camera`, `test_no_roll`.
- [ ] **Step 2: Run → FAIL. Step 3: Implement** with `scipy.spatial.transform.Rotation` (MuJoCo wxyz ↔ scipy xyzw; elevation axis = horizontal unit vector perpendicular to (pos − target) projected on the xy-plane). **Step 4: PASS.** Commit.
- [ ] **Step 5: Failing image/state tests** — `test_to_policy_image_flip` (a 2×2 test image with distinct corners maps to the pinned orientation; dtype/shape preserved), `test_to_policy_image_rejects_float` (raises TypeError on float input).
- [ ] **Step 6: Implement `to_policy_image`** with the flip `raw[::-1, ::-1]`; if Step 9 shows the recorded HDF5 frames use a different convention, change the flip once and update the test. PASS, commit.
- [ ] **Step 7: Sim tests (`@pytest.mark.sim`)** — `test_state_playback_exact` (atol 1e-8 at t ∈ {0, 50, T−1}), `test_rerender_base_view_matches_recorded` (mean abs diff < 3 vs `obs/agentview_rgb` after the same convention; skip with reason if that key is absent), `test_shifted_view_differs` (az+30 vs base > 5).
- [ ] **Step 8: Implement `apply_view`, `base_camera`, `rerender_demo`** — per frame: `env.sim.set_state_from_flattened(states[t])`, `env.sim.forward()`, render each view by `apply_view` then `env.sim.render(camera_name="agentview", width=128, height=128)`, restore base pose, render wrist; never replay actions. Env built once per demo with `env.reset_from_xml_string(postprocess_model_xml(h5[...].attrs["model_file"]))` as LIBERO's `create_dataset.py` does.
- [ ] **Step 9: Run sim tests on Kaggle** (same notebook as Task 3, new version: `pytest -m sim -v` + save a 3×3 PNG grid via `python -m viewshift.render --grid`). Expected: all PASS. Download log + PNG to `results/05_render_check/`, `RUN.md`. Commit, push.

### Task 5: Viewpoint preview and LeRobot datasets (spec T6)

**Files:**
- Create: `viewshift/build_dataset.py`, `tests/test_build_dataset.py`, `tests/fixtures/make_fake_h5.py`, `notebooks/10_render.ipynb`

**Interfaces:**
- Consumes: `rerender_demo`, `VIEW_SETS`, `TEST12` (Task 4); `control_freq` from `results/00_smoke/env.json`.
- Produces:
  - `FEATURES: dict` exactly as spec T6 (`observation.images.front`, `observation.images.wrist` video (128,128,3); `observation.state` float32 (8,); `action` float32 (7,)).
  - `plan_episodes(demos: list[tuple[str, int, int]], views: list[ViewSpec]) -> list[EpisodeRow]` (`EpisodeRow(demo_key, task_id, view_name, length)`; one row per demo × view, demo-major order).
  - `check_chunk_fits(min_len: int, chunk_size: int) -> None` (raises ValueError when chunk_size > min_len).
  - CLI `python -m viewshift.build_dataset --suite libero_spatial --views {TRAIN1,TRAIN3,TRAIN5} --demos <dir> --out <dir> [--no-wrist] [--tasks 0-9] [--preview]`; writes the dataset (`LeRobotDataset.create(... fps=control_freq, use_videos=True)`, `add_frame` with `"task"`, `save_episode`, `finalize`) and `<out>/episode_index.csv`.

- [ ] **Step 1: Failing tests** (non-sim, fake 2-demo HDF5 of 15 and 30 frames):

```python
def test_one_episode_per_view():
    rows = plan_episodes([("demo_0", 0, 15), ("demo_1", 0, 30)], TRAIN3)
    assert [r.length for r in rows] == [15, 15, 15, 30, 30, 30]
    assert [r.view_name for r in rows[:3]] == [v.name for v in TRAIN3]

def test_chunk_guard():
    with pytest.raises(ValueError):
        check_chunk_fits(min_len=15, chunk_size=20)

def test_features_schema():
    assert FEATURES["observation.images.front"]["shape"] == (128, 128, 3)
    assert FEATURES["observation.state"]["shape"] == (8,)
    assert FEATURES["action"]["shape"] == (7,)
```

- [ ] **Step 2: FAIL. Step 3: Implement. Step 4: PASS.** Commit, push.
- [ ] **Step 5: Notebook `viewshift-policy-10-render`** (T4, internet): download demos, `--preview` → `preview_test12.png`. Download it.
- [ ] **Step 6: STOP (who: him) — show the preview grid; he approves TEST12 or names replacements.** Any change goes into `camera.py` + `docs/decisions.md` before Step 7.
- [ ] **Step 7: Build TRAIN1, TRAIN3, TRAIN5 (and a TRAIN5 `--no-wrist` copy only if Task 6 Step 1 shows input features can't be dropped by flag)** as a Save & Run All run; save outputs as private Kaggle dataset `viewshift-policy-data`. Expected episode counts 500 / 1,500 / 2,500; `LeRobotDataset(repo_id=..., root=...)` loads frame 0 with the four features. If over 11 h: split by `--tasks` and merge with `lerobot.datasets.aggregate` (read its v0.7.1 API first).
- [ ] **Step 8:** `results/10_render/RUN.md` (counts, wall time, version URL), commit, push.

### Task 6: Arms, training wrapper, baseline A1 (spec T7)

**Files:**
- Create: `viewshift/arms.py`, `configs/arms.yaml`, `viewshift/train.py`, `tests/test_arms.py`, `notebooks/20_train.ipynb`

**Interfaces:**
- Consumes: datasets from Task 5 (root dirs), `docs/budget.md` steps/batch from Task 3.
- Produces:
  - `Arm` dataclass and `ARMS: dict[str, Arm]` for A1–A6, D1, D2 exactly as spec T7.
  - `build_train_cmd(arm: Arm, data_root: Path, out: Path, steps: int, batch: int, resume: bool = False) -> list[str]`.
  - CLI `python -m viewshift.train --arm A1 --data <dir> --out <dir> [--resume] [--encoder <path>]`.

- [ ] **Step 1: Read** `src/lerobot/scripts/lerobot_train.py` and `configs/policies.py` at v0.7.1: how input features are chosen (needed for A6 front-only) and how nested `image_transforms.tfs` kwargs are passed (CLI vs JSON config). Note findings in `docs/notes.md`.
- [ ] **Step 2: Failing tests**

```python
def test_cmd_a1():
    cmd = build_train_cmd(ARMS["A1"], Path("/d/TRAIN1"), Path("/o/A1"), steps=60000, batch=32)
    for flag in ["--policy.type=act", "--dataset.root=/d/TRAIN1", "--steps=60000",
                 "--batch_size=32", "--save_freq=10000", "--seed=1000",
                 "--policy.chunk_size=50", "--policy.n_action_steps=50", "--output_dir=/o/A1"]:
        assert flag in cmd

def test_equal_compute():
    acts = [a for a in ARMS.values() if a.policy == "act"]
    cmds = [build_train_cmd(a, Path("/d"), Path("/o"), 60000, 32) for a in acts]
    assert all("--steps=60000" in c and "--batch_size=32" in c for c in cmds)

def test_dp_overrides():
    c = build_train_cmd(ARMS["D1"], Path("/d"), Path("/o"), 60000, 32)
    assert "--policy.noise_scheduler_type=DDIM" in c and "--policy.num_inference_steps=10" in c

def test_resume_flag():
    assert "--resume=true" in build_train_cmd(ARMS["A1"], Path("/d"), Path("/o"), 60000, 32, resume=True)

def test_arms_yaml_matches_code(): ...  # load configs/arms.yaml, compare field by field with ARMS
```

- [ ] **Step 3: FAIL. Step 4: Implement** (augment arm: enable transforms and set affine `degrees=(-15,15), translate=(0.1,0.1)` by the mechanism found in Step 1; `--encoder` loads weights via Task 8's loader after policy construction — leave the flag raising NotImplementedError until Task 8). **Step 5: PASS.** Commit, push.
- [ ] **Step 6: Kaggle quota check** (Settings → Kaggle GPU; remaining vs run estimate). **500-step smoke of A1** interactively: loss at step 500 < loss at step 1 log line.
- [ ] **Step 7: Full A1** — Save & Run All in `viewshift-policy-20-train-A1`; checkpoints to `/kaggle/working/A1`. Check log every 20–30 min. If the session ends early, resume once with `--resume` and verify the first logged step after resume = last saved step + `log_freq` (Review Focus 5).
- [ ] **Step 8:** Final checkpoint into private dataset `viewshift-policy-ckpts/A1`; download logs (+ checkpoint if < 50 MB) to `results/20_train_A1/`, `RUN.md`. Check: final loss < loss at step 1,000; `ACTPolicy.from_pretrained(<dir>)` loads. Commit, push.

### Task 7: Statistics and evaluation harness, A1 base-view gate (spec T8)

**Files:**
- Create: `viewshift/stats.py`, `viewshift/evaluate.py`, `tests/test_stats.py`, `tests/test_evaluate.py`, `notebooks/30_eval.ipynb`

**Interfaces:**
- Consumes: `make_env`, `get_init_states`, `obs_to_state` (Task 3); `apply_view`, `base_camera`, `to_policy_image`, `VIEW_SETS` (Task 4); checkpoints (Task 6).
- Produces:
  - `wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]`
  - `pooled(episodes: list[dict], views: set[str]) -> tuple[float, float, float]`
  - `paired_bootstrap_diff(a: list[dict], b: list[dict], n_boot: int = 10000, seed: int = 0) -> tuple[float, float, float]` (paired by `(view, task_id, init_id)`)
  - `load_episodes(path: Path) -> list[dict]`; `done_keys(path) -> set[tuple]`
  - `run_episode(env, policy_fn, view, base, init_state, horizon, settle_steps=10, record_frames=False) -> dict`
  - `policy_fn` protocol: `Callable[[dict], np.ndarray]` taking `{"front": uint8 HWC, "wrist": uint8 HWC, "state": float32 (8,), "task": str}` and returning a 7-dim action; `torch_policy_fn(ckpt_dir) -> policy_fn` (mirrors v0.7.1 `scripts/lerobot_eval.py` pre/post processors); Task 12 adds `onnx_policy_fn`.
  - CLI `python -m viewshift.evaluate --ckpt <dir> | --onnx <dir> --arm <name> --views TEST12 --tasks 0-9 --inits 0-9 --seed 0 --horizon <from env.json> --out <dir>/episodes.jsonl [--record task=0,init=0]`. JSON line keys: `arm, view, d_az, d_el, task_id, init_id, seed, success, steps`.

- [ ] **Step 1: Failing tests**

```python
def test_wilson_9_of_10():
    lo, hi = wilson(9, 10)
    assert abs(lo - 0.596) < 0.005 and abs(hi - 0.982) < 0.005

def test_wilson_bounds():
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0

def test_bootstrap_identical_zero():
    eps = [{"view": "v", "task_id": t, "init_id": 0, "success": t % 2 == 0} for t in range(10)]
    m, lo, hi = paired_bootstrap_diff(eps, eps)
    assert m == 0 and lo <= 0 <= hi

def test_jsonl_resume(tmp_path):
    p = tmp_path / "e.jsonl"
    p.write_text('{"view":"az+0_el+0","task_id":0,"init_id":0,"seed":0,"success":true}\n')
    assert done_keys(p) == {("az+0_el+0", 0, 0, 0)}
```

Sim tests: `test_view_survives_reset` (after reset + `set_init_state` + `apply_view(az+30)`: `sim.model.cam_pos[agentview]` equals requested pos within 1e-9, rendered frame differs from base by > 5) and `test_eval_image_matches_render_path` (same state rendered through `rerender_demo` and through `run_episode`'s observation path → identical arrays).
- [ ] **Step 2: FAIL. Step 3: Implement** (episode order: reset → set_init_state → apply_view → 10 settle steps with `[0,0,0,0,0,0,-1]` → loop; `apply_view` again after any internal reset). **Step 4: non-sim PASS** on Pi; sim tests on Kaggle CPU session. Commit, push.
- [ ] **Step 5: Gate** — `viewshift-policy-30-eval` (CPU only): A1 on `--views az+0_el+0` (100 episodes). **Expected ≥ 70%.** Below: train A1 with chunk 20 and with chunk 100 (one run each, Task 6 Step 7), re-gate; still below → **STOP and ask him.** Record per-episode time in `results/30_eval_A1_gate/RUN.md`. Commit, push.

### Task 8: Cross-view contrastive pre-training and encoder loading (spec T9)

**Files:**
- Create: `viewshift/pretrain.py`, `viewshift/backbone.py`, `tests/test_pretrain.py`, `tests/test_backbone.py`, `notebooks/40_pretrain.ipynb`
- Modify: `viewshift/train.py` (`--encoder` now calls the loader)

**Interfaces:**
- Consumes: TRAIN5 dataset + `episode_index.csv` (Task 5).
- Produces:
  - `pair_sampler(index_csv: Path, stride: int = 5, seed: int = 0) -> list[tuple[int, int]]`
  - `info_nce(z1: Tensor, z2: Tensor, temperature: float = 0.1) -> Tensor`
  - `CrossViewEncoder(nn.Module)` (resnet18 ImageNet → avgpool → MLP 512→512→128); `train_xview(...)` CLI `python -m viewshift.pretrain --data <dir> --out <dir> --epochs 30 --max-hours 3 --batch 256 --lr 3e-4 --wd 1e-4`; saves `encoder_resnet18.pt` (resnet keys only, no `fc`, no MLP) and `pretrain_log.json` (loss per epoch, retrieval top-1 for ImageNet init and final).
  - `load_encoder_into_act(policy, path) -> int`; `load_encoder_into_diffusion(policy, path) -> int` (raise on any unmatched backbone key).

- [ ] **Step 1: Failing tests** — `test_info_nce_perfect_pairs_low` (z1 == z2 → loss < loss with z2 shuffled), `test_pairs_same_moment_different_view` (from a fake CSV: every pair shares demo_key and frame, differs in view), `test_load_act_all_keys` (save a fresh resnet18 state without `fc`; load into a small `ACTPolicy` built from config with 128×128 inputs; returned count == number of backbone params; tensors equal), `test_load_diffusion_all_keys` (same for `diffusion.rgb_encoder.backbone`, mapping resnet names to Sequential indices).
- [ ] **Step 2: FAIL. Step 3: Implement** (augment = color jitter only). **Step 4: PASS.** Commit, push.
- [ ] **Step 5: Kaggle run** `viewshift-policy-40-pretrain` (T4) after a quota check. Check: final retrieval top-1 > 2 × ImageNet-init top-1. Save encoder to `viewshift-policy-ckpts/xview`; download `pretrain_log.json` to `results/40_pretrain/`, `RUN.md`. Commit, push. If the check fails: report it, still train A5 (negative results count).

### Task 9: Train and evaluate all arms (spec T10)

**Files:**
- Create: `results/20_train_<arm>/RUN.md`, `results/30_eval_<arm>/episodes.jsonl` + `RUN.md` per arm

**Interfaces:**
- Consumes: Tasks 5–8.

- [x] **Step 1:** Evaluate A1 on full TEST12 (1,200 episodes, CPU session). Done 2026-12-26 in a GPU session (`results/30_eval_A1/`).
- [ ] **Step 2:** For each arm in order **A4, A2, A5, A3, A6, D1, D2**: quota check → train (Task 6 Step 7 procedure) → evaluate on TEST12 in a CPU session while the next arm trains. A6 = whichever of A4/A5 has higher pooled held-out success; D2 adds `--encoder` only if A5 > A4 (paired bootstrap CI excludes 0).
  - Progress: Done 2026-12-26: A4, A2, A5; 2026-12-27: A3, A6 (= A4 setup, front camera only); 2026-12-29: D1, D2 (no encoder) (`results/30_eval_<arm>/`). All 8 arms done.
- [ ] **Step 3: Check** each finished arm: `wc -l episodes.jsonl` == 1200. Commit + push after each arm.
- [ ] **Step 4: Null-result gate:** if neither A2, A4 nor A5 beats A1 on pooled held-out success (bootstrap CI excludes 0), **STOP and ask him** before Task 13's README (decisions.md).
- [ ] Optional (budget left): A1 and best arm with seeds 1001, 1002. Cut order if short: D2, D1, A6, A3.

### Task 10: Report, tables, plot (spec T11)

**Files:**
- Create: `viewshift/report.py`, `tests/test_report.py`, `tests/fixtures/episodes_small.jsonl`

**Interfaces:**
- Consumes: `load_episodes`, `wilson`, `pooled`, `paired_bootstrap_diff` (Task 7); `TEST12` (Task 4).
- Produces: `python -m viewshift.report --results results/ --out docs/figures/` → `main_table.md`, `shift_plot.png`, `summary.json`, `edge_table.md` (when `results/edge/` exists); `--check README.md` → exit 0 if every table cell in README equals the recomputed one, else exit 1 listing mismatches. View groups: base `{az+0_el+0}`; interpolation `{az±10, az±30 at el+0}`; extrapolation `{az±50, az±60 at el+0}`; elevation `{az+0_el+15, az-30_el+15, az+30_el+15}`; held-out = TEST12 minus base.

- [x] **Step 1: Failing tests** — `test_table_from_fixture` (fixture: arm X 3/4 successes on base → cell `75.0 (30.1–95.4)`; check exact string format `"{rate:.1f} ({lo:.1f}–{hi:.1f})"` in percent), `test_check_detects_edit` (README with one altered cell → exit code 1), `test_groups_partition_heldout` (groups' union == held-out, pairwise disjoint).
- [x] **Step 2: FAIL. Step 3: Implement** (plot per spec T11: x = |Δaz| ∈ {0,10,30,50,60} pooled over ±, whiskers = Wilson; elevation views as separate markers). **Step 4: PASS.** Commit, push.

  - Done 2026-12-29 (code 2026-12-25), from all 8 arms: `docs/figures/main_table.md`, `shift_plot.png`, `summary.json`. Changes from the plan, both following the occluded-view decision (decisions.md, 2026-12-24): the headline group is the 9 clear held-out views, with occluded (az-50, az-60) and far (az+50, +60) as separate columns; the plot uses signed azimuth with one panel per arm (A1 in grey in each), because pooling ±50/±60 would mix occluded and clear views. Training views are marked on each panel. `--check README.md` runs in Task 13, when the README exists. `edge_table.md` comes with Task 12.

### Task 11: ONNX export (spec T12)

**Files:**
- Create: `viewshift/export_onnx.py`, `tests/test_export.py`

**Interfaces:**
- Consumes: checkpoint dirs (Task 6/9).
- Produces: `ActInference(nn.Module)`, `DiffusionInference` (encoder + one-step denoiser), `export(ckpt: Path, out_dir: Path, opset: int = 18) -> None` (writes `*.onnx` + `norm.json`), `parity(ckpt: Path, out_dir: Path, n: int = 32) -> float`, `numpy_pre(obs: dict, norm: dict) -> dict[str, np.ndarray]`, `numpy_post(actions: np.ndarray, norm: dict) -> np.ndarray`; `onnx_policy_fn(out_dir) -> policy_fn` added to `evaluate.py`.

- [x] **Step 1: Failing tests** — `test_parity_random_act` (small randomly initialised ACT, 128×128, chunk 50 → `parity < 1e-4`), `test_norm_roundtrip` (`numpy_post(numpy_pre-normalized action)` round-trips within 1e-6), `test_onnx_input_names` (`["front", "wrist", "state"]` → `["actions"]`, actions shape (1, 50, 7)).
- [x] **Step 2: FAIL. Step 3: Implement. Step 4: PASS.** Commit, push.
- [x] **Step 5:** Export the best arm's checkpoint on the Pi (download from `viewshift-policy-ckpts`); `parity < 1e-4` → write to `results/edge/export.json`. Fallbacks per spec T12. Commit, push.

  - Done 2026-12-29 with A4 (his choice): parity 3.8e-6, `results/edge/`. Changes: numpy pre/post and the ONNX session live in `viewshift/onnx_io.py` (no torch import, for the Pi); `export_onnx` re-exports them. `DiffusionInference` is not built, because the edge arm is ACT. A4's checkpoint came from notebook 22's output, not a `viewshift-policy-ckpts` dataset.

### Task 12: INT8 search, Pi latency, quantized closed loop (spec T13)

**Files:**
- Create: `viewshift/quantize.py`, `viewshift/bench.py`, `tests/test_quantize.py`, `tests/test_bench.py`

**Interfaces:**
- Consumes: `export`, `onnx_policy_fn` (Task 11); `evaluate` CLI (Task 7).
- Produces: `node_groups(model_path) -> dict[str, list[str]]`; `quantize(model_path, out_path, fp32_groups: set[str], calib: np.ndarray) -> None` (`quantize_static`, QDQ, per-channel, `nodes_to_exclude`); `bench(model_path, threads: int, warmup: int = 50, runs: int = 500) -> dict` (`p50_ms`, `p99_ms`); CLI `python -m viewshift.quantize --onnx <dir> --calib <npz> --trials 60 --out results/edge/` → `pareto.json`, `int8_full/`, `int8_knee/`; `python -m viewshift.bench --onnx <dir> --out results/edge/bench_<name>.json`.

- [ ] **Step 1: Failing tests** — `test_groups_cover_all_quantizable_nodes` (every Conv/MatMul/Gemm node of a small exported ACT appears in exactly one group), `test_all_fp32_equals_original` (`fp32_groups` = all → outputs equal within 1e-6), `test_bench_returns_ordered` (`p50_ms <= p99_ms`, both > 0, on a tiny model with runs=20).
- [ ] **Step 2: FAIL. Step 3: Implement** (Optuna `NSGAIIISampler(seed=0)`, 60 trials, objectives: action-chunk MSE vs FP32 on 512 held-out frames; Pi p50 at 1 thread). **Step 4: PASS.** Commit.
- [ ] **Step 5: Run on the Pi** (check `uptime` load < 1.5 first): search, then `bench` for FP32, full INT8 and knee at threads 1 and 4. Commit results.
- [ ] **Step 6: Closed loop** (Kaggle CPU): FP32, full INT8, knee on views `{az+0_el+0, az±30_el+0, az±50_el+0}` × 10 tasks × 10 inits via `evaluate --onnx` → `results/edge/eval_<name>/episodes.jsonl`. Extend `report.py` edge table (spec T13 columns) + a test from a fixture. Commit, push.

### Task 13: README, demo GIF, release, profile entry (spec T15; T14 optional before it)

**Files:**
- Create: `README.md`, `viewshift/demo.py`, `tests/test_demo.py`, `docs/figures/demo.gif`

**Interfaces:**
- Consumes: `evaluate --record` frames (Task 7), report outputs (Task 10).
- Produces: `make_gif(frames: dict[tuple[str, str], list[np.ndarray]], out: Path, fps: int = 10) -> None` (2 rows = arms, 3 cols = views, 128 px tiles, text labels).

- [ ] **Optional T14** (only if quota/time remain): LIBERO-Plus camera check for A1 and the best arm in a separate notebook, per spec T14; drop on any install conflict.
- [ ] **Step 1: Failing test** — `test_make_gif_grid` (2×3 grid of 5 blank frames → GIF with 5 frames of size (256, 384)).
- [ ] **Step 2: FAIL. Step 3: Implement. Step 4: PASS.**
- [ ] **Step 5:** Record frames (task 0, init 0; views az+0, az+30, az+50; A1 and best arm) on Kaggle CPU; build GIF (< 10 MB).
- [ ] **Step 6:** README per spec outline (summary with headline vs A1, question with LIBERO-Plus and MINERVA citations, setup, results tables pasted from `report.py`, edge, limits, reproduce, attribution) and the approved wording. `python -m viewshift.report --check README.md` → exit 0. CI green.
- [ ] **Step 7: STOP (who: him) — he approves the README.** Then `git tag v1.0 && git push --tags`.
- [ ] **Step 8: STOP (who: him)** — draft the project entry for `~/Documents/job_hunt/profile/me.md` (one line + 3–5 bullets, numbers only from `results/`) and new tools for `## Tools`; save only after he approves. Same for `bullet_bank.yaml` and `story_bank.yaml`.
- [ ] **Step 9:** Final message: repo URL, headline result vs A1, GPU hours used, what was cut, what is open.
