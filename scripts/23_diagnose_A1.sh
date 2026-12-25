# Evaluation only: how the task-input A1 fails, and whether replanning more often (executing 25 or
# 10 of the 50 predicted steps) helps. Init states 10-19, training view.
OUT=/kaggle/working; mkdir -p $OUT/logs
CKPT=$(find /kaggle/input -type d -path '*A1/last/pretrained_model' | head -1)
[ -n "$CKPT" ] || { echo "no A1 checkpoint attached"; exit 1; }
PIDS=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((i % 2)) python -m viewshift.diagnose --ckpt "$CKPT" \
    --n-action-steps 50 25 10 --shard $i/4 --out $OUT/diagnose > $OUT/logs/diagnose.$i.log 2>&1 &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait $p || { tail -n 30 $OUT/logs/diagnose.*.log; exit 1; }; done
cat $OUT/diagnose/diagnose.?.jsonl > $OUT/diagnose/diagnose.jsonl
python - <<'P'
import json
e = [json.loads(x) for x in open("/kaggle/working/diagnose/diagnose.jsonl")]
for k in (50, 25, 10):
    r = [x for x in e if x["n_action_steps"] == k]
    print(k, sum(x["success"] for x in r), "/", len(r),
          [sum(x["success"] for x in r if x["task_id"] == t) for t in range(10)])
P
