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
