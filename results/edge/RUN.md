# Edge: ONNX export of A4

- 2026-12-29, on the Raspberry Pi 5 (CPU): `python -m viewshift.export_onnx --ckpt
  <A4>/last/pretrained_model --out <dir>` (opset 18, 38 s including the parity check).
- Checkpoint: A4 (ACT, TRAIN5, task input), weights only (207 MB) downloaded from the output
  of notebook `viewshift-policy-22-train-a1-a4-task`.
- Graph: `front`, `wrist` (1x3x128x128, normalised) and `state` (1x18, normalised) to
  `actions` (1x50x7, normalised). The VAE encoder is not in the graph (ACT uses a zero latent at
  inference), so the file is 137 MB. It is not committed (over 50 MB); the command above
  rebuilds it. Normalisation: `norm_A4.json` (LeRobot's saved stats; images use ImageNet
  mean/std).
- Parity, PyTorch against ONNX Runtime, 32 random inputs: max abs difference 3.8e-6 on the
  normalised actions (limit 1e-4).
- Whole policy, `onnx_policy_fn` (numpy pre/post, no torch) against `torch_policy_fn` (LeRobot
  processors), 30 steps replanning every 10 moves: max abs difference 1.1e-6 on the actions
  sent to the robot.
- Details: `export.json`. Latency and INT8 come in Task 12.
