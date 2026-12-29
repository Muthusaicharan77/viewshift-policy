# Notes on LeRobot 0.7.1

- **Input features:** `make_policy` fills `policy.input_features` from the dataset only when it is
  empty. Passing it as JSON on the CLI drops the wrist camera (A6); no separate dataset is needed.
- **Image transforms:** `--dataset.image_transforms.tfs=<JSON>` replaces the whole dict, so the
  augment arm lists all six transforms. At most 3 of them are applied per frame.
- **Resume:** needs `--config_path=<out>/checkpoints/last/pretrained_model/train_config.json` with
  `--resume=true`; the other settings come from that file and CLI flags override them.
- **Extras:** `lerobot-train` needs the `training` extra (accelerate), Diffusion Policy the
  `diffusion` extra.
- **Runs longer than one session (Diffusion Policy):** LeRobot builds the cosine learning-rate
  schedule from `--steps`, so a first part run with `--steps=30000` would decay to zero halfway.
  Part 1 is told `--steps=60000` and `viewshift.train --stop-at 30000` ends it once
  `checkpoints/last` points at `030000` (LeRobot moves `last` only after the checkpoint is
  written); part 2 resumes with `--resume`. `--save_freq=30000` keeps one 3 GB checkpoint per arm.
  A repeated lerobot flag overrides the earlier one. On Kaggle's T4 it ran at 1.9 steps/s
  (the 1.06 steps/s estimate came from synthetic batches), so 60,000 steps take about 8.8 h and
  would fit one session; the split stays as a fallback.
