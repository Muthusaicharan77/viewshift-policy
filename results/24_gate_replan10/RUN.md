# 24 gate, replanning every 10 moves

- Notebook `viewshift-policy-24-gate-replan10` version 1 (private, GPU T4 x2), commit `9ba16fa`,
  2026-12-26; script `scripts/24_gate_replan10.sh`. Queued about 3 h on Kaggle; ran 20 minutes.
- Checkpoints: the task-input A1 and A4 from `viewshift-policy-22-train-a1-a4-task` (trained with
  chunk 50, `n_action_steps=50`), evaluated with `--n-action-steps 10`.
- Training view `az+0_el+0`, tasks 0-9 x init states 0-9 (the gate's own 100 episodes), seed 0.
- Simulator tests: 7 passed.

| Arm | Success | 95% Wilson | Per task 0-9 |
|---|---|---|---|
| A1 | 93/100 | 86-97% | 10 7 10 10 9 7 10 10 10 10 |
| A4 | 99/100 | 95-100% | 10 10 10 10 10 10 10 10 10 9 |

- Gate (at least 70%): **passed**. Same episodes as before: A1 61 (first run), 64 (task input,
  50 moves), 93 (task input, 10 moves).
- 15.5-16.4 s per episode in each of 4 processes.
