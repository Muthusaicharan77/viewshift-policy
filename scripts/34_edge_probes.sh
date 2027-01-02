# Task 12: the search's latency objective came from a Kaggle Xeon, where INT8 is slower than
# FP32; on the Pi it is faster (docs/problems.md 20). Build one probe per group (full INT8 with
# only that group in FP32) from the same calibration ranges; the Pi times them and
# viewshift.pi_cost predicts each trial's Pi latency from them.
OUT=/kaggle/working; mkdir -p /tmp/fp32 /tmp/probes
SUMS=$(find /kaggle/input -name SHA256SUMS | head -1); ROOT=$(dirname "$SUMS")
[ -n "$SUMS" ] || { echo "edge models not attached"; exit 1; }
(cd "$ROOT" && sha256sum -c SHA256SUMS) || exit 1
cp "$ROOT/fp32_policy.onnx" /tmp/fp32/policy.onnx; cp "$ROOT/fp32_norm.json" /tmp/fp32/norm.json
CACHE=$(find /kaggle/input -name calib_ranges.json | head -1)
[ -n "$CACHE" ] || { echo "ranges missing"; exit 1; }
ARGS=(--build int8_full=)
for G in stem layer1 layer2 layer3 layer4 proj enc0 enc1 enc2 enc3 dec0 head; do
  ARGS+=(--build "probe_$G=$G"); done
python -m viewshift.quantize --onnx /tmp/fp32 --cache "$CACHE" --out /tmp/probes "${ARGS[@]}"
# the full-INT8 rebuild must equal the one the search kept
[ "$(sha256sum < /tmp/probes/int8_full/policy.onnx | cut -d' ' -f1)" = \
  1bf9207e723b12e381198a0c3d8e783b01b989ca840edd55065a62beb5f4cc33 ] \
  || { echo "int8_full rebuild differs"; exit 1; }
for D in /tmp/probes/probe_*; do cp $D/policy.onnx $OUT/$(basename $D)_policy.onnx; done
cd $OUT && sha256sum probe_*_policy.onnx | tee PROBES.sha256; ls -l $OUT
