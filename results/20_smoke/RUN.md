# 20 smoke: dataset reload, two arms side by side, resume

- Notebook `viewshift-policy-20-smoke` version 1 (private, T4 x2), commit `ef7e0ae`, 2026-12-25;
  script `scripts/20_smoke.sh`. 6.5 minutes.
- **Datasets:** TRAIN1 / TRAIN3 / TRAIN5 reload with 500 / 1,500 / 2,500 episodes and
  62,250 / 186,750 / 311,250 frames; first, middle and last frame of each have the four features.
- **Speed:** A1 and A4 at the same time, one T4 and 2 loader workers each: about 4.7 steps/s per
  arm; waiting for data about 3 ms per step. 60k steps take about 3.6 h for both arms together.
- **Loss** (step 50 -> 500): A1 14.41 -> 2.12, A4 14.47 -> 2.12.
- **Resume:** A1 resumed from step 500 logs step 550 next (loss 2.00, then 1.95 at 600).
