# Decisions

Approved 2026-12-24, before any code. Anything outside this list is a new question.

## Repo
- Name: `viewshift-policy` (Python package `viewshift`). Public on GitHub from the start, so Kaggle
  and Colab notebooks can clone it without a token.
- Description: "Simulation study: viewpoint-robust robot imitation learning (ACT, Diffusion Policy
  on LIBERO) with INT8 deployment on a Raspberry Pi 5".
- Licence: MIT for code. LIBERO data (CC BY 4.0) is credited in the README and never committed.
- Push to `main` after each finished task. Never force-push or rewrite history.

## Compute
- GPU budget: as much as the spec needs (estimate about 33 GPU-hours), spread over Kaggle quota
  weeks (30 h weekly). Colab's free GPU may be used too, under the same rules.
- Per run: within Kaggle's 12 h session limit (spec cap: 11 h).
- GPU: Kaggle T4 (the spec's timings assume T4). Internet on in notebooks.
- Evaluations run in CPU-only sessions.
- Notebooks: private, named `viewshift-policy-<step>` (for example `viewshift-policy-00-smoke`).
- Storage between sessions: private Kaggle datasets (one per rendered training set, one for
  checkpoints).
- Result files (metrics, logs, plots, checkpoints under 50 MB, demo frames) are downloaded from
  his notebooks into `results/`. No dataset copies.
- Cut order if quota or time runs short: D2, D1, A6, A3 (keep A1, A2, A4, A5).

## Secrets
- None needed (all data is public on Hugging Face). If a token is ever needed, he adds it himself as
  a Kaggle or Colab secret.

## Claims
- README wording: "A simulation study of viewpoint robustness for small robot manipulation
  policies (LIBERO, MuJoCo); not deployed on a physical robot."
- In applications: "personal research project (simulation)".
- Every number comes from a run in `results/`.

## Done
- CI green; `python -m viewshift.report --check README.md` exits 0; arms A1, A2, A4 and A5 evaluated
  on all 12 views; edge table with an FP32 and one INT8 row; tag `v1.0`.
- If no fix helps (a null or negative result): stop and ask him before writing the README.

## Open design choices handled by the spec
- Test viewpoints: he approves the preview grid (T6).
- Baseline below 70% base-view success: chunk sizes 20 and 100 tried once each, then stop and ask (T8).

## Added 2026-12-24 (after the T6 preview)
- **Test viewpoints:** TEST12 kept unchanged. The preview (tasks 0, 3, 6, 9) shows the scene's
  wooden cabinet in the foreground at az-50 and az-60, hiding the gripper and most of the
  workspace; every other test view is clear. These two are reported as their own "occluded" group.
  - Headline metric: success pooled over the 9 clear held-out views (900 episodes per arm).
  - Occluded group: az-50 and az-60 pooled (200 episodes per arm), reported next to it.
  - The training view az-40 (TRAIN3, TRAIN5) is also partly occluded; kept as is.
  - The cabinet stays in the scene (standard LIBERO, comparable with other work).
- **Compute:** his instruction is "best results". No arm is cut for budget: Diffusion Policy trains
  the full 60k steps (resumed from a checkpoint across two runs), and every arm gets all 1,200
  evaluation episodes, run in GPU sessions (CPU-only sessions render on the CPU and are too slow).
  Colab's free T4 is used next to Kaggle (Colab: 2 CPUs, so CPU-heavy steps run on Kaggle first).
  This exceeds the 33 GPU-hour estimate; it spreads over more quota weeks. The cut order applies
  only if he asks to stop.

## Added 2026-12-25 (after the first A1/A4 run)
- **Task number as a policy input** (approved by him): every arm gets the LIBERO task id as 10
  one-hot values appended to the 8-dim robot state. Tasks 7 and 9 have the same start scene and
  differ only in which bowl is meant; without this input no arm can tell them apart. All 10 tasks
  stay in. A1 and A4 are retrained. Runs without the input are kept as a record
  (`results/30_eval_A1_gate/`) and are not part of the comparison.

## Added 2026-12-26 (after the chunk retries and the failure check)
- **Every arm replans every 10 moves** (approved by him): `n_action_steps=10` for all ACT arms
  (chunk 50) and both Diffusion Policy arms. In the failure check the task-input A1 scored 73/100
  running all 50 predicted moves, 86 at 25 and 87 at 10 (init states 10-19). Chunk 20 also passed
  the gate (85/100) but would have meant retraining A1 and A4.
- The task-input A1 and A4 checkpoints (trained with `n_action_steps=50`) are reused; evaluation
  sets 10 with `--n-action-steps`, and every episode record stores the value used.
- A1 is re-gated on the gate's own episodes (init states 0-9) before other arms train.
- Cost: the policy runs 5 times as often per episode. The Pi latency budget (T13) must allow one
  inference per 0.5 s at 20 Hz.
