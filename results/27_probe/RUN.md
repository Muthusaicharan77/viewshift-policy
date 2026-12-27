# 27 probe: what six backbones' layer4 features say about positions, per test view

- Notebook `viewshift-policy-27-probe-encoders` version 1 (private, GPU T4 x2), commit `7ab5c2a`,
  2026-12-27; script `scripts/27_probe_encoders.sh`. Simulator test: passed. Rendering 7 min.
- Frames: every 5th frame of demos 40-49 of all 10 tasks, 2504 moments x 16 views.
- Ridge probe on the flattened layer4 map (512 x 4 x 4), fit on the 5 TRAIN5 views of demos 40-44
  (alpha chosen on demo 44 from 1e1-1e5), tested on demos 45-49. Targets: hand, bowl 1, bowl 2 and
  plate positions. Inputs normalised with ImageNet statistics, as in ACT.

Mean position error, cm (mean of the four objects):

| Backbone | alpha | az+0_el+0 | az-60_el+0 | az-50_el+0 | az-30_el+0 | az-10_el+0 | az+10_el+0 | az+30_el+0 | az+50_el+0 | az+60_el+0 | az+0_el+15 | az-30_el+15 | az+30_el+15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| imagenet | 1000 | 5.5 | 15.5 | 12.3 | 8.8 | 7.8 | 8.2 | 8.0 | 9.5 | 13.7 | 12.2 | 14.1 | 11.6 |
| xview | 100000 | 7.2 | 14.7 | 12.0 | 8.2 | 7.6 | 7.5 | 8.0 | 9.9 | 12.7 | 10.6 | 11.6 | 11.5 |
| A1 | 1000 | 7.8 | 16.5 | 12.1 | 8.7 | 8.9 | 7.5 | 8.3 | 10.5 | 15.2 | 12.3 | 13.2 | 12.3 |
| A2 | 1000 | 7.9 | 26.2 | 13.6 | 8.3 | 7.4 | 7.4 | 6.8 | 9.5 | 13.5 | 10.8 | 13.8 | 11.9 |
| A4 | 10000 | 8.2 | 302.1 | 42.7 | 15.3 | 12.4 | 10.7 | 10.9 | 18.8 | 69.5 | 58.7 | 62.3 | 56.4 |
| A5 | 100000 | 6.0 | 14.0 | 10.6 | 6.5 | 6.0 | 6.3 | 6.7 | 8.5 | 11.6 | 10.2 | 10.9 | 11.1 |

Base-view retrieval top-1 (pooled features; does the same moment from this view find its base-view
frame among 1250-odd candidates):

| Backbone | az+0_el+0 | az-60_el+0 | az-50_el+0 | az-30_el+0 | az-10_el+0 | az+10_el+0 | az+30_el+0 | az+50_el+0 | az+60_el+0 | az+0_el+15 | az-30_el+15 | az+30_el+15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| imagenet | 1.00 | 0.00 | 0.00 | 0.00 | 0.08 | 0.08 | 0.01 | 0.00 | 0.00 | 0.02 | 0.01 | 0.00 |
| xview | 1.00 | 0.02 | 0.20 | 0.66 | 0.70 | 0.72 | 0.60 | 0.33 | 0.06 | 0.02 | 0.02 | 0.01 |
| A1 | 1.00 | 0.00 | 0.00 | 0.00 | 0.05 | 0.08 | 0.01 | 0.00 | 0.00 | 0.03 | 0.00 | 0.00 |
| A2 | 1.00 | 0.00 | 0.00 | 0.01 | 0.14 | 0.15 | 0.02 | 0.00 | 0.00 | 0.05 | 0.01 | 0.01 |
| A4 | 1.00 | 0.01 | 0.03 | 0.04 | 0.10 | 0.08 | 0.04 | 0.01 | 0.01 | 0.01 | 0.01 | 0.00 |
| A5 | 1.00 | 0.03 | 0.21 | 0.66 | 0.72 | 0.71 | 0.60 | 0.29 | 0.06 | 0.02 | 0.04 | 0.01 |

Backbone drift during policy training (relative L2 from its start): A1 0.125 (from imagenet), A2 0.136 (from imagenet), A4 0.133 (from imagenet), A5 0.157 (from xview).

- The xview and A5 probes chose the largest alpha tried (the grid's edge); their errors are already
  the lowest, so a wider grid would not change the reading.
- A4's probe extrapolates badly off the training views (302 cm at az-60): its features move far
  outside the range the probe was fit on, though A4's policy succeeds there 99 times in 100.
