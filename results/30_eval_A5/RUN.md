# 30 eval A5: all 12 test views

- Notebook `viewshift-policy-25-train-a2-a5` version 1 (private, GPU T4 x2),
  commit `fe72b85`, 2026-12-26; script `scripts/25_train_A2_A5.sh`.
- Checkpoint: A5 trained in the same notebook (`results/20_train_A5/`), `n_action_steps=10`.
- 12 views x 10 tasks x 10 init states = 1,200 episodes (checked: 1,200 lines, all keys unique),
  seed 0, 4 processes on 2 GPUs, 15.9 s per episode per process.

| View | Group | Success | 95% Wilson | Per task 0-9 |
|---|---|---|---|---|
| az+0_el+0 | base | 95/100 | 89-98% | 10 9 10 9 10 7 10 10 10 10 |
| az-60_el+0 | occluded | 33/100 | 25-43% | 2 0 8 10 1 0 2 2 3 5 |
| az-50_el+0 | occluded | 54/100 | 44-63% | 6 0 8 9 7 0 1 10 5 8 |
| az-30_el+0 | clear | 93/100 | 86-97% | 10 6 10 10 10 8 9 10 10 10 |
| az-10_el+0 | clear | 91/100 | 84-95% | 10 6 10 10 9 8 10 10 8 10 |
| az+10_el+0 | clear | 95/100 | 89-98% | 9 9 10 10 9 10 10 10 8 10 |
| az+30_el+0 | clear | 94/100 | 88-97% | 10 10 10 10 9 7 10 9 9 10 |
| az+50_el+0 | clear | 92/100 | 85-96% | 8 9 10 10 10 8 9 9 9 10 |
| az+60_el+0 | clear | 78/100 | 69-85% | 7 7 9 10 2 5 9 9 10 10 |
| az+0_el+15 | clear | 57/100 | 47-66% | 9 8 9 5 0 1 8 6 6 5 |
| az-30_el+15 | clear | 53/100 | 43-62% | 9 9 8 1 0 5 9 4 7 1 |
| az+30_el+15 | clear | 40/100 | 31-50% | 0 5 5 3 1 0 9 9 3 5 |

Pooled, percent (95% Wilson):

- base view: 95.0 (88.8-97.8)
- clear held-out views (9, headline): 77.0 (74.1-79.6)
- occluded views (az-50, az-60): 43.5 (36.8-50.4)

Difference to A1, percentage points (paired bootstrap 95%): clear +28.6
(+24.4 to +32.7), occluded +6.5 (-3.0 to +15.5).
