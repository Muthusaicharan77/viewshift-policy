# Task 12: 256 calibration frames (demos 0-44) and 512 error frames (demos 45-49) from TRAIN5,
# A4's training set, as raw arrays for INT8 calibration on the Pi (viewshift/edge_frames.py).
OUT=/kaggle/working; mkdir -p $OUT
SRC=$(dirname "$(find /kaggle/input -type d -name libero_spatial_TRAIN5 | head -1)")
python -m viewshift.edge_frames --data "$SRC/libero_spatial_TRAIN5" --out $OUT/frames.npz || exit 1
python - <<'P'
import numpy as np
z = np.load("/kaggle/working/frames.npz")
for k in z.files:
    print(k, z[k].shape, z[k].dtype)
print("front mean", z["calib_front"].mean(), "tasks", np.bincount(z["held_task_id"]))
P
ls -l $OUT/frames.npz
