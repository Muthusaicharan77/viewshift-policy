# Task 12 Step 6: A4 as FP32 ONNX, full INT8 and the knee INT8 (from the private dataset
# viewshift-policy-edge-models, the exact files benchmarked on the Pi) on views az 0, +-30, +-50
# x 10 tasks x 10 inits (500 episodes each), replanning every 10 moves, onnxruntime on the CPU
# with 1 thread per process.
OUT=/kaggle/working; mkdir -p $OUT/logs $OUT/eval
SUMS=$(find /kaggle/input -name SHA256SUMS | head -1); SRC=$(dirname "$SUMS")
[ -n "$SUMS" ] || { echo "no edge models attached"; exit 1; }
(cd "$SRC" && sha256sum -c SHA256SUMS) || exit 1
ROOT=/tmp/edge  # the dataset is flat (<model>_policy.onnx, <model>_norm.json)
for M in fp32 int8_full int8_knee; do
  mkdir -p $ROOT/$M && cp "$SRC/${M}_policy.onnx" $ROOT/$M/policy.onnx \
    && cp "$SRC/${M}_norm.json" $ROOT/$M/norm.json || exit 1
done
VIEWS="0,0;-30,0;30,0;-50,0;50,0"
for M in fp32 int8_full int8_knee; do
  PIDS=()
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$((i % 2)) python -m viewshift.evaluate --arm A4_$M --views "$VIEWS" \
      --onnx "$ROOT/$M" --threads 1 --n-action-steps 10 --shard $i/4 \
      --out $OUT/eval/$M.$i.jsonl > $OUT/logs/eval_$M.$i.log 2>&1 & PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait $p || { tail -n 30 $OUT/logs/eval_$M.*.log; exit 1; }; done
  cat $OUT/eval/$M.?.jsonl > $OUT/eval/$M.jsonl
  python - $M <<'P'
import sys
from pathlib import Path
from viewshift.evaluate import load_episodes
e = load_episodes(Path(f"/kaggle/working/eval/{sys.argv[1]}.jsonl"))
assert len(e) == 500 and {x["n_action_steps"] for x in e} == {10}, (len(e),)
assert len({(x["view"], x["task_id"], x["init_id"]) for x in e}) == 500
for v in sorted({x["view"] for x in e}):
    r = [x["success"] for x in e if x["view"] == v]
    print(sys.argv[1], v, sum(r), "/", len(r))
P
  grep -h 's/episode' $OUT/logs/eval_$M.*.log | tail -2
done
