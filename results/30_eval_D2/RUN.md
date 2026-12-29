# 30 eval D2: all 12 test views

- Notebook `viewshift-policy-29-eval-d1-d2` version 1 (private, GPU T4 x2), commit `6fb007c`,
  2026-12-29; script `scripts/29_eval_D1_D2.sh`.
- Checkpoint: D2 after 60,000 steps (`results/20_train_D2/`), `n_action_steps=10`, DDIM with 10
  denoising steps.
- 12 views x 10 tasks x 10 init states = 1,200 episodes (checked: 1,200 lines, all keys unique),
  seed 0, 4 processes on 2 GPUs, 16.5 s per episode per process.

| View | Group | Success | 95% Wilson | Per task 0-9 |
|---|---|---|---|---|
| az+0_el+0 | base | 94/100 | 88-97% | 10 8 10 10 9 10 9 9 9 10 |
| az-50_el+0 | occluded | 95/100 | 89-98% | 10 9 10 10 9 9 10 10 9 9 |
| az-60_el+0 | occluded | 93/100 | 86-97% | 10 8 10 10 10 10 9 10 6 10 |
| az-30_el+0 | clear | 93/100 | 86-97% | 10 7 10 10 9 10 9 10 8 10 |
| az-10_el+0 | clear | 93/100 | 86-97% | 9 9 10 10 9 10 9 10 9 8 |
| az+10_el+0 | clear | 92/100 | 85-96% | 10 6 10 10 10 10 7 10 10 9 |
| az+30_el+0 | clear | 90/100 | 83-94% | 10 7 10 10 9 8 10 10 7 9 |
| az+50_el+0 | clear | 94/100 | 88-97% | 10 9 10 10 10 9 10 10 9 7 |
| az+60_el+0 | clear | 93/100 | 86-97% | 10 9 10 10 9 10 9 10 7 9 |
| az+0_el+15 | clear | 87/100 | 79-92% | 8 9 10 8 9 6 10 10 7 10 |
| az-30_el+15 | clear | 92/100 | 85-96% | 10 8 10 10 9 8 9 10 8 10 |
| az+30_el+15 | clear | 84/100 | 76-90% | 8 10 9 9 9 3 8 10 9 9 |

Pooled, percent (95% Wilson):

- base view: 94.0 (87.5-97.2)
- clear held-out views (9, headline): 90.9 (88.8-92.6)
- occluded views (az-50, az-60): 94.0 (89.8-96.5)

Difference, percentage points (paired bootstrap 95%):

- D2 - A4 (same five views, ACT): clear -6.6 (-8.7 to -4.4), occluded -5.0 (-8.5 to -2.0).
- D2 - D1 (five views against one): clear +10.7 (+7.6 to +13.8), occluded +33.0 (+26.0 to +40.0).

D and A arms differ in the whole policy and its training recipe (learning rate 1e-4 against
1e-5, horizon 64 against chunk 50, two observation steps against one), not only in the
action head. One seed per arm.
