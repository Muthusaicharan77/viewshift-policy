# Compute budget (measured)

Replaces the estimates in the spec's "Training budget" section. Measured on 2026-12-24 in
`results/00_smoke/` on a Kaggle T4. Approved budget (`docs/decisions.md`): about 33 GPU-hours,
spread over 30 h quota weeks, at most 11 h per run.

## Measured rates

| What | Rate | Note |
|---|---|---|
| ACT training, batch 32 | 5.70 it/s | synthetic batches: real runs with video decoding are slower |
| Diffusion Policy training, batch 32 | 1.06 it/s | 278 M params (LeRobot default UNet) |
| LIBERO render, 128x128, GPU | 787 frames/s | after the EGL fix (`viewshift/gl.py`) |
| LIBERO env.step, two cameras, GPU session | 25.4 steps/s | single process |
| LIBERO env.step, CPU-only session | about 2.9 steps/s | measured with CPU rendering (llvmpipe) on the GPU machine; a CPU-only session renders the same way |

Demos: 500, length 75 / 124 / 197 (min / median / max). Horizon 240 steps.

## Per-run times

| Run | Work | Time | GPU h |
|---|---|---|---|
| Dataset render (TRAIN1+3+5) | 9 views + 3 wrist passes over 500 demos, about 0.4 M frames | rendering about 10 min at 787 frames/s; video encoding not measured yet | 1–2 |
| ACT arm (A1–A6) | 60,000 x 32 | 2.9 h at 5.7 it/s (more with data loading) | 3 each → 18 |
| Pre-training (T9) | ≤ 30 epochs | ≤ 3 h (spec estimate, not measured) | 3 |
| DP arm (D1, D2) at 60,000 x 32 | | **15.7 h: over the 11 h run cap** | — |

ACT at 60k x 32 is under the spec's 6 h threshold, so all ACT arms keep 60k steps.

## Evaluation: the spec's plan does not fit

The spec puts evaluations in CPU-only sessions at an estimated 3–5 s per episode. Measured: a
CPU-only session renders on the CPU at about 2.9 env steps/s. One arm is 1,200 episodes; at about
200 steps on average (successes about 125–150 steps, failures run to 240) that is 240,000 steps:

| Where | Steps/s | Per arm | 8 arms |
|---|---|---|---|
| CPU-only session, 1 process | 2.9 | about 23 h (over the 12 h session limit) | — |
| GPU session, 1 process | 25 | about 2.7 h | about 21 GPU h |
| GPU session, 4 processes | not measured | maybe 1 h if physics scales across the 4 cores | maybe 8 GPU h |

## Decisions needed before Task 6

1. **Diffusion Policy.** 60k steps no longer fits one run. Options:
   - a) 20k steps for D1 and D2: 5.2 h each, 10.5 GPU h. Unequal compute with the ACT arms,
     stated in the README.
   - b) Smaller UNet (`down_dims` 256/512/1024 instead of 512/1024/2048, about a quarter of the
     parameters) at 60k steps. Speed not measured yet; one 5-minute check before deciding.
   - c) Drop D1 and D2 (already first in the cut order). The study becomes ACT-only.
2. **Where evaluations run.** CPU-only sessions are too slow. Options:
   - a) GPU sessions with 4 parallel env processes. Measure the speed-up in Task 7 first.
   - b) GPU sessions, single process: about 2.7 GPU h per arm.
   - c) Fewer episodes per arm (e.g. 5 inits instead of 10: 600 episodes), which widens the
     confidence intervals.

## Totals

| Item | GPU h |
|---|---|
| Render | 1–2 |
| ACT arms (6) | 18 |
| Pre-training | 3 |
| DP, option a | 10.5 |
| Evaluation, 8 arms, GPU 4 processes / 1 process | 8 / 21 |
| **Total** | **about 41 / 55** |

Both are over the approved 33 GPU h. Without DP (option 1c) and with parallel evaluation of the
6 ACT arms (about 6 GPU h): about 29 GPU h.
