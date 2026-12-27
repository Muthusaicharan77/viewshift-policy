# 20 train A5

- Notebook `viewshift-policy-25-train-a2-a5` version 1 (private, T4 x2, one GPU per arm), commit
  `fe72b85`, 2026-12-26; script `scripts/25_train_A2_A5.sh`. Simulator tests: 7 passed.
- TRAIN5 (five training views), backbone started from the cross-view encoder of `viewshift-policy-40-pretrain` (`encoder: 100 tensors` in the log).
- 60,000 steps, batch 32, chunk 50, `n_action_steps=10`, task number as input, seed 1000;
  3 h 30 min of training. Final loss 0.201.
- Loss log: `loss.txt` (every 200 steps). Settings: `train_config.json`.
- Checkpoint (with optimizer state) stays in the notebook's output at `A5/last`.
- Result on the 12 test views: `results/30_eval_A5/RUN.md`.
