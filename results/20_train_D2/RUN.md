# 20 train D2

- Diffusion Policy (LeRobot 0.7.1), TRAIN5 (views az 0, -40, +40, -20, +20), front and wrist cameras, task number as input.
- Two notebooks, one GPU per arm (T4 x2), because 60,000 steps might not fit one session:
  `viewshift-policy-29-train-d1-d2-part1` (commit `6cecb0b`, 2026-12-28) ran with `--steps=60000`
  and stopped at checkpoint 030000 (`--stop-at 30000`); `viewshift-policy-29-train-d1-d2-part2`
  (commit `97babe7`, 2026-12-29) resumed it to 060000. Simulator tests: 7 passed.
  Training time 4 h 21 min + 4 h 18 min (about 1.9 steps/s; one session would have been enough).
- 60,000 steps, batch 32, seed 1000, horizon 64, 2 observation steps, `n_action_steps=10`,
  DDIM 10 steps, ResNet-18 from ImageNet, no crop. Learning rate 1e-4 (LeRobot's Diffusion Policy
  preset; the ACT arms use 1e-5). Final loss 0.010.
- Loss log: `loss.txt` (every 200 steps; part 2 starts at line 151). Settings: `train_config.json`.
- Checkpoint (with optimizer state) stays in the part 2 notebook's output at `D2/last`.
- Result on the 12 test views: `results/30_eval_D2/RUN.md`.
