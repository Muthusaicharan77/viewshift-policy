# 40 pretrain: cross-view contrastive encoder ("xview")

- Notebook `viewshift-policy-40-pretrain` version 1 (private, one T4 used), commit `8877714`,
  2026-12-25; script `scripts/40_pretrain.sh`. 22 minutes including setup.
- resnet18 (ImageNet start, frozen batch norm), 30 epochs, batch 256 pairs, AdamW 3e-4, colour
  jitter only. 63,240 front-camera frames of TRAIN5 (every 5th frame, 5 views).
- Demos 45-49 of each task were held out and used only for the retrieval check.
- **Loss** 2.83 (epoch 1) -> 0.062 (epoch 30).
- **Cross-view retrieval top-1** on 1,000 held-out pairs: 0.000 (ImageNet) -> 0.917.
  The planned check (more than twice the ImageNet value) passes, but is a weak test because that
  value is zero.
- The held-out demos use the same five training views, so this does not show generalisation to new
  viewpoints. That is what arm A5 measures.
- The encoder (45 MB) stays in the notebook's output: `xview/encoder_resnet18.pt`.
