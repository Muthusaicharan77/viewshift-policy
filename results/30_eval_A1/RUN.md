# 30 eval A1: all 12 test views

- Notebook `viewshift-policy-26-eval-a1-a4-test12` version 1 (private, GPU T4 x2),
  commit `fe72b85`, 2026-12-26; script `scripts/26_eval_A1_A4_test12.sh`.
- Checkpoint: task-input A1 from `viewshift-policy-22-train-a1-a4-task` (trained with `n_action_steps=50`), evaluated with `--n-action-steps 10`.
- 12 views x 10 tasks x 10 init states = 1,200 episodes (checked: 1,200 lines, all keys unique),
  seed 0, 4 processes on 2 GPUs, 19.3 s per episode per process.

| View | Group | Success | 95% Wilson | Per task 0-9 |
|---|---|---|---|---|
| az+0_el+0 | base | 93/100 | 86-97% | 10 8 10 10 9 7 10 10 10 9 |
| az-60_el+0 | occluded | 15/100 | 9-23% | 0 0 3 0 0 1 0 6 0 5 |
| az-50_el+0 | occluded | 59/100 | 49-68% | 4 7 10 2 0 9 3 9 6 9 |
| az-30_el+0 | clear | 17/100 | 11-26% | 6 2 0 2 0 5 0 0 1 1 |
| az-10_el+0 | clear | 83/100 | 74-89% | 10 7 10 10 8 9 9 9 5 6 |
| az+10_el+0 | clear | 72/100 | 63-80% | 10 1 10 7 10 10 10 7 4 3 |
| az+30_el+0 | clear | 29/100 | 21-39% | 5 0 2 1 8 4 2 2 3 2 |
| az+50_el+0 | clear | 38/100 | 29-48% | 1 5 8 5 8 2 1 1 2 5 |
| az+60_el+0 | clear | 37/100 | 28-47% | 1 5 4 1 8 0 1 6 1 10 |
| az+0_el+15 | clear | 85/100 | 77-91% | 8 9 8 10 8 7 10 9 8 8 |
| az-30_el+15 | clear | 29/100 | 21-39% | 10 3 2 6 0 6 0 0 1 1 |
| az+30_el+15 | clear | 46/100 | 37-56% | 9 0 4 6 5 0 4 6 4 8 |

Pooled, percent (95% Wilson):

- base view: 93.0 (86.3-96.6)
- clear held-out views (9, headline): 48.4 (45.2-51.7)
- occluded views (az-50, az-60): 37.0 (30.6-43.9)
