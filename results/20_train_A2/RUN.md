# 20 train A2

- Notebook `viewshift-policy-25-train-a2-a5` version 1 (private, T4 x2, one GPU per arm), commit
  `fe72b85`, 2026-12-26; script `scripts/25_train_A2_A5.sh`. Simulator tests: 7 passed.
- TRAIN1 (training view only) with image augmentation (all six transforms, affine ±15°, translate 0.1).
- 60,000 steps, batch 32, chunk 50, `n_action_steps=10`, task number as input, seed 1000;
  5 h 01 min of training. Final loss 0.233.
- Loss log: `loss.txt` (every 200 steps). Settings: `train_config.json`.
- Checkpoint (with optimizer state) stays in the notebook's output at `A2/last`.
- Result on the 12 test views: `results/30_eval_A2/RUN.md`.
