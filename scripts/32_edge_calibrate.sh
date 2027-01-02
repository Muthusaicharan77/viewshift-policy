# Task 12: INT8 calibration ranges for A4's FP32 ONNX (the exact file made on the Pi, from the
# private dataset viewshift-policy-edge-models) on the 256 calibration frames of
# viewshift-policy-30-edge-frames. Calibrating on the Pi stalled it (docs/problems.md 19); the Pi's
# search reuses these ranges.
OUT=/kaggle/working; mkdir -p $OUT /tmp/fp32
SUMS=$(find /kaggle/input -name SHA256SUMS | head -1); ROOT=$(dirname "$SUMS")
[ -n "$SUMS" ] || { echo "edge models not attached"; exit 1; }
(cd "$ROOT" && sha256sum -c SHA256SUMS) || exit 1
cp "$ROOT/fp32_policy.onnx" /tmp/fp32/policy.onnx; cp "$ROOT/fp32_norm.json" /tmp/fp32/norm.json
FRAMES=$(find /kaggle/input -name frames.npz | head -1)
python -c "import onnxruntime; print('onnxruntime', onnxruntime.__version__)"
python -m viewshift.quantize --onnx /tmp/fp32 --frames "$FRAMES" --calibrate-only $OUT/calib_ranges.json \
  || exit 1
python -c "import json; d=json.load(open('$OUT/calib_ranges.json')); print(list(d)[:5], len(str(d)))"
ls -l $OUT
