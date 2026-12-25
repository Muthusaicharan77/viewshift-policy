# Notes on LeRobot 0.7.1

- **Input features:** `make_policy` fills `policy.input_features` from the dataset only when it is
  empty. Passing it as JSON on the CLI drops the wrist camera (A6); no separate dataset is needed.
- **Image transforms:** `--dataset.image_transforms.tfs=<JSON>` replaces the whole dict, so the
  augment arm lists all six transforms. At most 3 of them are applied per frame.
- **Resume:** needs `--config_path=<out>/checkpoints/last/pretrained_model/train_config.json` with
  `--resume=true`; the other settings come from that file and CLI flags override them.
- **Extras:** `lerobot-train` needs the `training` extra (accelerate), Diffusion Policy the
  `diffusion` extra.
