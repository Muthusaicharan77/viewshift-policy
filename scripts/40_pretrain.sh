# Cross-view pre-training of the resnet18 encoder on TRAIN5.
SRC=$(dirname "$(find /kaggle/input -type d -name libero_spatial_TRAIN5 | head -1)")
cp -r "$SRC" /tmp/data
python -m viewshift.pretrain --data /tmp/data/libero_spatial_TRAIN5 --out /kaggle/working/xview
ls -l /kaggle/working/xview
python - <<'P'
import json
l = json.load(open("/kaggle/working/xview/pretrain_log.json"))
a, b = l["retrieval_top1_init"], l["retrieval_top1_final"]
print(f"check final > 2 x init: {b:.3f} > {2 * a:.3f} -> {b > 2 * a}")
P
