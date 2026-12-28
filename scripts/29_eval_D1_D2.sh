# Task 9: D1 and D2 (60,000 steps, from viewshift-policy-29-train-d1-d2-part2) on all 12 test
# views, 1,200 episodes each, replanning every 10 moves (their own n_action_steps).
OUT=/kaggle/working; mkdir -p $OUT/logs $OUT/eval
for A in D1 D2; do
  CKPT=$(find /kaggle/input -type d -path "*$A/last/pretrained_model" | head -1)
  [ -n "$CKPT" ] || { echo "no $A checkpoint attached"; exit 1; }
  PIDS=()
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$((i % 2)) python -m viewshift.evaluate --arm $A --views TEST12 \
      --ckpt "$CKPT" --shard $i/4 --out $OUT/eval/$A.$i.jsonl \
      > $OUT/logs/eval_$A.$i.log 2>&1 & PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait $p || { tail -n 30 $OUT/logs/eval_$A.*.log; exit 1; }; done
  cat $OUT/eval/$A.?.jsonl > $OUT/eval/$A.jsonl
  python - $A <<'P'
import sys
from pathlib import Path
from viewshift.evaluate import load_episodes
e = load_episodes(Path(f"/kaggle/working/eval/{sys.argv[1]}.jsonl"))
assert len(e) == 1200 and {x["n_action_steps"] for x in e} == {10}, (len(e),)
for v in sorted({x["view"] for x in e}):
    r = [x["success"] for x in e if x["view"] == v]
    print(sys.argv[1], v, sum(r), "/", len(r))
P
  grep -h 's/episode' $OUT/logs/eval_$A.*.log | tail -2
done
