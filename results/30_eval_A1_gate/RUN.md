# 30 gate: A1 and A4 on the training view

- Notebook `viewshift-policy-20-train-a1-a4` version 1 (private, T4 x2), commit `0ef1e9b`,
  2026-12-25; script `scripts/20_train_A1_A4.sh`. Simulator tests at the start: 7 passed.
- View az+0_el+0, 10 tasks x 10 init states, seed 0, horizon 240. Chunk 50, 60k steps, batch 32.

| Arm | Success | 95% CI (Wilson) | Task 0 1 2 3 4 5 6 7 8 9 | Without tasks 7 and 9 |
|---|---|---|---|---|
| A1 | 61/100 | 51-70% | 9 7 9 9 7 5 6 1 5 3 | 57/80 (71%) |
| A4 | 61/100 | 51-70% | 8 8 9 10 4 8 9 3 1 1 | 57/80 (71%) |

- **Gate (A1 >= 70%): not passed.** Next: chunk 20 and chunk 100, one run each (`scripts/21_chunk_retries.sh`).
- **Tasks 7 and 9 look the same to the policy.** LIBERO's scene files (BDDL) give both the same
  layout: one bowl on the stove, one on the cabinet. Task 7 wants the first, task 9 the second.
  LeRobot's ACT has no language or task input, so nothing tells it which one is meant.
  Whether the failures there are in fact the wrong bowl is measured at the end of the retry run.
