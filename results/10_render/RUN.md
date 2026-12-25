# 10 render: preview and training datasets

## Preview (Colab, 2026-12-24)
- Colab free T4 (2 CPUs, 12 GB RAM), commits `0556364` / `dd47dfd`
- `python -m viewshift.build_dataset --preview` -> TEST12 grid of task 0
- `python -m viewshift.render --tasks 0,3,6,9 --views=...` -> candidate grid
- Finding: at az-50 and az-60 (also az-45, and the training view az-40) the cabinet is in the
  foreground and hides the gripper and workspace. Decision (his, option 1): keep TEST12; headline
  over the 9 clear held-out views, az-50/az-60 reported as an occluded group (`docs/decisions.md`).

## Encoder choice (Pi bench, 2026-12-24)
| Encoder | s/episode (Pi) | mean abs err /255 | kB/episode |
|---|---|---|---|
| LeRobot default (AV1, yuv420p, crf 30) | 1.32 | 1.48 | 61 |
| H.264 yuv420p crf 18 | 1.22 | 1.60 | 102 |
| **H.264 yuv444p crf 12 (used)** | 1.30 | 0.66 | 161 |

The yuv420p error floor comes from chroma subsampling; full chroma halves the gap between
training frames and the raw renders used at evaluation.

## Check run (Kaggle, interactive, T4, 4 CPUs), commit `4e8d00f`
- Task 0 only, TRAIN1/3/5 from one render pass: 50 / 150 / 250 episodes, 5,068 / 15,204 /
  25,340 frames, 1,154 s. Sizes 28 / 83 / 138 MB. All three reload with the four features,
  fps 20, images (3, 128, 128).

## Full build (Kaggle, Save & Run All, version 1 "build TRAIN1-3-5 at 4e8d00f")
- Notebook `viewshift-policy-10-render`, GPU T4, started 2026-12-24.
- Result: complete, 18,764 s (5.2 h; 3.2 h were expected). `build_stats.json`:

| Set | Episodes | Frames | Size |
|---|---|---|---|
| TRAIN1 | 500 | 62,250 | 319 MB |
| TRAIN3 | 1,500 | 186,750 | 967 MB |
| TRAIN5 | 2,500 | 311,250 | 1.6 GB |

- The notebook's last cell (reload check) did not run: it lacked `%%bash`. The reload is checked at
  the start of `viewshift-policy-20-smoke` instead.
