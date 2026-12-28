# 30 eval A3: all 12 test views

- Notebook `viewshift-policy-28-train-a3-a6` version 1 (private, GPU T4 x2),
  commit `70dbe08`, 2026-12-27; script `scripts/28_train_A3_A6.sh`.
- Checkpoint: A3 trained in the same notebook (`results/20_train_A3/`), `n_action_steps=10`.
- 12 views x 10 tasks x 10 init states = 1,200 episodes (checked: 1,200 lines, all keys unique),
  seed 0, 4 processes on 2 GPUs, 12.1 s per episode per process.

| View | Group | Success | 95% Wilson | Per task 0-9 |
|---|---|---|---|---|
| az+0_el+0 | base | 95/100 | 89-98% | 9 10 10 10 10 10 10 10 6 10 |
| az-60_el+0 | occluded | 100/100 | 96-100% | 10 10 10 10 10 10 10 10 10 10 |
| az-50_el+0 | occluded | 99/100 | 95-100% | 10 10 10 10 10 10 10 10 10 9 |
| az-30_el+0 | clear | 96/100 | 90-98% | 10 10 10 10 10 8 10 10 8 10 |
| az-10_el+0 | clear | 97/100 | 92-99% | 10 10 10 10 10 8 10 10 9 10 |
| az+10_el+0 | clear | 93/100 | 86-97% | 10 9 10 10 10 9 10 10 5 10 |
| az+30_el+0 | clear | 97/100 | 92-99% | 10 10 10 10 10 10 10 10 7 10 |
| az+50_el+0 | clear | 95/100 | 89-98% | 10 9 10 10 10 9 10 10 7 10 |
| az+60_el+0 | clear | 96/100 | 90-98% | 10 9 10 10 10 10 10 10 7 10 |
| az+0_el+15 | clear | 95/100 | 89-98% | 10 10 10 9 10 10 9 10 8 9 |
| az-30_el+15 | clear | 96/100 | 90-98% | 10 10 9 10 10 10 9 10 9 9 |
| az+30_el+15 | clear | 97/100 | 92-99% | 10 10 10 10 9 9 10 10 9 10 |

Pooled, percent (95% Wilson):

- base view: 95.0 (88.8-97.8)
- clear held-out views (9, headline): 95.8 (94.3-96.9)
- occluded views (az-50, az-60): 99.5 (97.2-99.9)

Difference to A1, percentage points (paired bootstrap 95%): clear +47.3
(+43.9 to +50.7), occluded +62.5 (+55.5 to +69.0).
