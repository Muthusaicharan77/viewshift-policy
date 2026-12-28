# 20 train A6

- Notebook `viewshift-policy-28-train-a3-a6` version 1 (private, T4 x2, one GPU per arm), commit
  `70dbe08`, 2026-12-27; script `scripts/28_train_A3_A6.sh`. Simulator tests: 7 passed.
- TRAIN5 (five views), front camera only (A4's setup without the wrist camera).
- 60,000 steps, batch 32, chunk 50, `n_action_steps=10`, task number as input, seed 1000;
  3 h 12 min of training. Final loss 0.235.
- Loss log: `loss.txt` (every 200 steps). Settings: `train_config.json`.
- Checkpoint (with optimizer state) stays in the notebook's output at `A6/last`.
- Result on the 12 test views: `results/30_eval_A6/RUN.md`.
