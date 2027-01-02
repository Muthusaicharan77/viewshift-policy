# Task 12: INT8 search for A4 on a Kaggle CPU (the Pi restarted under sustained load,
# docs/problems.md 19): 60 NSGA-III trials over which layer groups stay FP32, objectives = action
# MSE against FP32 on the 512 error frames and p50 latency at 1 thread on this CPU. Calibration
# ranges come from viewshift-policy-32-edge-calibrate. The Pi times only the chosen models.
OUT=/kaggle/working; mkdir -p $OUT /tmp/fp32
SUMS=$(find /kaggle/input -name SHA256SUMS | head -1); ROOT=$(dirname "$SUMS")
[ -n "$SUMS" ] || { echo "edge models not attached"; exit 1; }
(cd "$ROOT" && sha256sum -c SHA256SUMS) || exit 1
cp "$ROOT/fp32_policy.onnx" /tmp/fp32/policy.onnx; cp "$ROOT/fp32_norm.json" /tmp/fp32/norm.json
FRAMES=$(find /kaggle/input -name frames.npz | head -1)
CACHE=$(find /kaggle/input -name calib_ranges.json | head -1)
[ -n "$FRAMES" ] && [ -n "$CACHE" ] || { echo "frames or ranges missing"; exit 1; }
nproc; lscpu | grep 'Model name'
python -m viewshift.quantize --onnx /tmp/fp32 --frames "$FRAMES" --cache "$CACHE" --trials 60 \
  --threads 4 --out $OUT/models --json $OUT/pareto.json > $OUT/search.log 2>&1 \
  || { tail -40 $OUT/search.log; exit 1; }
grep '^{' $OUT/search.log | tail -3
python - <<'P'
import json
r = json.load(open("/kaggle/working/pareto.json"))
print("pareto", r["pareto"], "knee", r["knee"], "fp32 p50", r["fp32_p50_ms_1t"])
for i in r["pareto"]:
    t = r["trials"][i]
    print(i, round(t["mse"], 6), round(t["p50_ms_1t"], 1), t["fp32_groups"])
P
cd $OUT/models && for M in int8_full int8_knee; do
  cp $M/policy.onnx ../${M}_policy.onnx && cp $M/norm.json ../${M}_norm.json; done
cd $OUT && sha256sum int8_full_policy.onnx int8_full_norm.json int8_knee_policy.onnx int8_knee_norm.json
rm -r $OUT/models; ls -l $OUT
