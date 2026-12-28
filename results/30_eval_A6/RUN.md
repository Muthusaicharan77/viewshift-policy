# 30 eval A6: all 12 test views

- Notebook `viewshift-policy-28-train-a3-a6` version 1 (private, GPU T4 x2),
  commit `70dbe08`, 2026-12-27; script `scripts/28_train_A3_A6.sh`.
- Checkpoint: A6 trained in the same notebook (`results/20_train_A6/`), `n_action_steps=10`.
- 12 views x 10 tasks x 10 init states = 1,200 episodes (checked: 1,200 lines, all keys unique),
  seed 0, 4 processes on 2 GPUs, 13.5 s per episode per process.

| View | Group | Success | 95% Wilson | Per task 0-9 |
|---|---|---|---|---|
| az+0_el+0 | base | 87/100 | 79-92% | 10 5 10 10 8 10 10 10 5 9 |
| az-60_el+0 | occluded | 80/100 | 71-87% | 9 8 8 9 5 7 8 9 9 8 |
| az-50_el+0 | occluded | 64/100 | 54-73% | 9 6 9 7 3 3 6 7 7 7 |
| az-30_el+0 | clear | 90/100 | 83-94% | 10 7 9 10 9 9 10 8 8 10 |
| az-10_el+0 | clear | 85/100 | 77-91% | 9 4 10 10 10 10 9 8 5 10 |
| az+10_el+0 | clear | 89/100 | 81-94% | 9 5 10 10 10 8 10 10 7 10 |
| az+30_el+0 | clear | 85/100 | 77-91% | 10 6 10 10 6 9 9 8 9 8 |
| az+50_el+0 | clear | 90/100 | 83-94% | 9 9 9 10 9 9 10 10 7 8 |
| az+60_el+0 | clear | 85/100 | 77-91% | 10 10 10 10 4 8 10 8 9 6 |
| az+0_el+15 | clear | 73/100 | 64-81% | 9 7 9 10 4 7 6 9 2 10 |
| az-30_el+15 | clear | 62/100 | 52-71% | 9 6 8 7 2 4 6 9 5 6 |
| az+30_el+15 | clear | 69/100 | 59-77% | 9 9 6 9 5 8 8 7 1 7 |

Pooled, percent (95% Wilson):

- base view: 87.0 (79.0-92.2)
- clear held-out views (9, headline): 80.9 (78.2-83.3)
- occluded views (az-50, az-60): 72.0 (65.4-77.8)

Difference to A1, percentage points (paired bootstrap 95%): clear +32.4
(+28.4 to +36.4), occluded +35.0 (+26.0 to +43.5).
