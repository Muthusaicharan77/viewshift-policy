# 30 eval A4: all 12 test views

- Notebook `viewshift-policy-26-eval-a1-a4-test12` version 1 (private, GPU T4 x2),
  commit `fe72b85`, 2026-12-26; script `scripts/26_eval_A1_A4_test12.sh`.
- Checkpoint: task-input A4 from `viewshift-policy-22-train-a1-a4-task` (trained with `n_action_steps=50`), evaluated with `--n-action-steps 10`.
- 12 views x 10 tasks x 10 init states = 1,200 episodes (checked: 1,200 lines, all keys unique),
  seed 0, 4 processes on 2 GPUs, 12.4 s per episode per process.

| View | Group | Success | 95% Wilson | Per task 0-9 |
|---|---|---|---|---|
| az+0_el+0 | base | 99/100 | 95-100% | 10 10 10 10 10 10 10 10 10 9 |
| az-60_el+0 | occluded | 99/100 | 95-100% | 10 10 10 10 10 9 10 10 10 10 |
| az-50_el+0 | occluded | 99/100 | 95-100% | 10 10 10 10 9 10 10 10 10 10 |
| az-30_el+0 | clear | 98/100 | 93-99% | 10 10 10 10 10 10 10 10 9 9 |
| az-10_el+0 | clear | 100/100 | 96-100% | 10 10 10 10 10 10 10 10 10 10 |
| az+10_el+0 | clear | 95/100 | 89-98% | 10 9 10 9 8 10 10 10 10 9 |
| az+30_el+0 | clear | 100/100 | 96-100% | 10 10 10 10 10 10 10 10 10 10 |
| az+50_el+0 | clear | 99/100 | 95-100% | 10 10 10 10 9 10 10 10 10 10 |
| az+60_el+0 | clear | 98/100 | 93-99% | 10 10 10 10 9 9 10 10 10 10 |
| az+0_el+15 | clear | 98/100 | 93-99% | 10 10 10 9 10 10 10 10 10 9 |
| az-30_el+15 | clear | 98/100 | 93-99% | 10 9 10 10 10 10 10 10 10 9 |
| az+30_el+15 | clear | 91/100 | 84-95% | 10 8 10 10 6 9 10 10 8 10 |

Pooled, percent (95% Wilson):

- base view: 99.0 (94.6-99.8)
- clear held-out views (9, headline): 97.4 (96.2-98.3)
- occluded views (az-50, az-60): 99.0 (96.4-99.7)

Difference to A1, percentage points (paired bootstrap 95%): clear +49.0
(+45.6 to +52.4), occluded +62.0 (+55.0 to +68.5).
