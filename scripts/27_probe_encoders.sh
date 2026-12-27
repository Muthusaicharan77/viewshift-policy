# Problem 18 check, evaluation only: linear probes on the layer4 features of six backbones
# (ImageNet, xview, and the trained A1, A2, A4, A5) predict hand, bowl and plate positions from
# each test view. Held-out demos 45-49; probes fit on the TRAIN5 views of demos 40-44.
OUT=/kaggle/working; mkdir -p $OUT/logs $OUT/probe
pip install -q pytest==9.2.0
LIBERO_DATA=/tmp/libero python -m pytest -m sim -q tests/test_probe_sim.py \
  > $OUT/logs/sim_tests.log 2>&1 || { tail -60 $OUT/logs/sim_tests.log; exit 1; }
tail -3 $OUT/logs/sim_tests.log

ENC=$(find /kaggle/input -name encoder_resnet18.pt | head -1)
[ -n "$ENC" ] || { echo "no xview encoder attached"; exit 1; }
ARGS=(--encoder "xview=$ENC")
for A in A1 A2 A4 A5; do
  CKPT=$(find /kaggle/input -type d -path "*$A/last/pretrained_model" | head -1)
  [ -n "$CKPT" ] || { echo "no $A checkpoint attached"; exit 1; }
  echo "$A: $CKPT"; ARGS+=(--ckpt "$A=$CKPT")
done
python -m viewshift.probe --demos /tmp/libero --out /tmp/probe "${ARGS[@]}" 2>&1 \
  | tee $OUT/logs/probe.log | grep -v '^task '
cp /tmp/probe/probe.json $OUT/probe/
