# 30 eval D1: all 12 test views

- Notebook `viewshift-policy-29-eval-d1-d2` version 1 (private, GPU T4 x2), commit `6fb007c`,
  2026-12-29; script `scripts/29_eval_D1_D2.sh`.
- Checkpoint: D1 after 60,000 steps (`results/20_train_D1/`), `n_action_steps=10`, DDIM with 10
  denoising steps.
- 12 views x 10 tasks x 10 init states = 1,200 episodes (checked: 1,200 lines, all keys unique),
  seed 0, 4 processes on 2 GPUs, 17.5 s per episode per process.

| View | Group | Success | 95% Wilson | Per task 0-9 |
|---|---|---|---|---|
| az+0_el+0 | base | 91/100 | 84-95% | 9 9 9 9 9 10 10 10 9 7 |
| az-50_el+0 | occluded | 67/100 | 57-75% | 9 8 9 10 7 2 3 10 1 8 |
| az-60_el+0 | occluded | 55/100 | 45-64% | 10 6 8 10 1 3 0 8 2 7 |
| az-30_el+0 | clear | 79/100 | 70-86% | 9 10 9 10 7 3 6 10 5 10 |
| az-10_el+0 | clear | 93/100 | 86-97% | 10 8 10 10 10 10 10 10 5 10 |
| az+10_el+0 | clear | 92/100 | 85-96% | 9 10 10 10 10 8 10 10 9 6 |
| az+30_el+0 | clear | 89/100 | 81-94% | 10 9 10 10 9 6 6 10 9 10 |
| az+50_el+0 | clear | 69/100 | 59-77% | 9 8 9 10 7 2 2 9 3 10 |
| az+60_el+0 | clear | 73/100 | 64-81% | 10 6 9 10 4 7 2 10 6 9 |
| az+0_el+15 | clear | 87/100 | 79-92% | 9 8 10 10 5 9 10 10 6 10 |
| az-30_el+15 | clear | 63/100 | 53-72% | 9 10 7 10 3 3 3 9 2 7 |
| az+30_el+15 | clear | 77/100 | 68-84% | 9 8 9 10 7 3 5 9 7 10 |

Pooled, percent (95% Wilson):

- base view: 91.0 (83.8-95.2)
- clear held-out views (9, headline): 80.2 (77.5-82.7)
- occluded views (az-50, az-60): 61.0 (54.1-67.5)

Difference, percentage points (paired bootstrap 95%):

- D1 - A1 (same view, ACT): clear +31.8 (+28.0 to +35.6), occluded +24.0 (+15.0 to +33.0).
  Diffusion Policy trained on the front view alone keeps most of its success on unseen views,
  where ACT (A1) falls to 48.4% clear held-out.

D and A arms differ in the whole policy and its training recipe (learning rate 1e-4 against
1e-5, horizon 64 against chunk 50, two observation steps against one), not only in the
action head. One seed per arm.
