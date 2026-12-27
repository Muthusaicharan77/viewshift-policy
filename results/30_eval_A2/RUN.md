# 30 eval A2: all 12 test views

- Notebook `viewshift-policy-25-train-a2-a5` version 1 (private, GPU T4 x2),
  commit `fe72b85`, 2026-12-26; script `scripts/25_train_A2_A5.sh`.
- Checkpoint: A2 trained in the same notebook (`results/20_train_A2/`), `n_action_steps=10`.
- 12 views x 10 tasks x 10 init states = 1,200 episodes (checked: 1,200 lines, all keys unique),
  seed 0, 4 processes on 2 GPUs, 14.3 s per episode per process.

| View | Group | Success | 95% Wilson | Per task 0-9 |
|---|---|---|---|---|
| az+0_el+0 | base | 97/100 | 92-99% | 10 9 10 10 10 9 10 10 10 9 |
| az-60_el+0 | occluded | 65/100 | 55-74% | 8 10 8 10 10 2 0 6 1 10 |
| az-50_el+0 | occluded | 67/100 | 57-75% | 10 10 10 10 3 3 0 9 2 10 |
| az-30_el+0 | clear | 67/100 | 57-75% | 8 10 9 9 1 8 0 9 4 9 |
| az-10_el+0 | clear | 90/100 | 83-94% | 10 10 10 10 7 9 9 10 7 8 |
| az+10_el+0 | clear | 98/100 | 93-99% | 10 10 10 9 10 10 10 10 9 10 |
| az+30_el+0 | clear | 93/100 | 86-97% | 10 10 10 10 10 8 10 7 10 8 |
| az+50_el+0 | clear | 95/100 | 89-98% | 10 7 10 10 9 10 10 10 10 9 |
| az+60_el+0 | clear | 93/100 | 86-97% | 10 10 10 8 10 9 10 10 7 9 |
| az+0_el+15 | clear | 98/100 | 93-99% | 10 10 10 10 10 10 10 10 9 9 |
| az-30_el+15 | clear | 64/100 | 54-73% | 8 8 10 3 4 10 2 9 4 6 |
| az+30_el+15 | clear | 96/100 | 90-98% | 10 10 10 10 9 9 10 9 10 9 |

Pooled, percent (95% Wilson):

- base view: 97.0 (91.5-99.0)
- clear held-out views (9, headline): 88.2 (86.0-90.2)
- occluded views (az-50, az-60): 66.0 (59.2-72.2)

Difference to A1, percentage points (paired bootstrap 95%): clear +39.8
(+36.2 to +43.3), occluded +29.0 (+20.0 to +38.0).
