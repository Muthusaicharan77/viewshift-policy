# Evaluation only: the task-input A1 and A4 (from viewshift-policy-22) replanning every 10 moves,
# the setting chosen for all arms on 2026-12-26. Training view, init states 0-9: the gate's own
# 100 episodes, so the result compares directly with 61 (first A1) and 64 (task input, 50 moves).
OUT=/kaggle/working; mkdir -p $OUT/logs $OUT/eval
pip install -q pytest==9.2.0
LIBERO_DATA=/tmp/libero python -m pytest -m sim -q tests/test_render.py tests/test_evaluate.py \
  > $OUT/logs/sim_tests.log 2>&1 || { tail -60 $OUT/logs/sim_tests.log; exit 1; }
tail -3 $OUT/logs/sim_tests.log
rm -r /tmp/libero

for A in A1 A4; do
  CKPT=$(find /kaggle/input -type d -path "*$A/last/pretrained_model" | head -1)
  [ -n "$CKPT" ] || { echo "no $A checkpoint attached"; exit 1; }
  PIDS=()
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$((i % 2)) python -m viewshift.evaluate --arm $A --views "0,0" \
      --n-action-steps 10 --ckpt "$CKPT" --shard $i/4 --out $OUT/eval/$A.$i.jsonl \
      > $OUT/logs/eval_$A.$i.log 2>&1 & PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait $p || { tail -n 30 $OUT/logs/eval_$A.*.log; exit 1; }; done
  cat $OUT/eval/$A.?.jsonl > $OUT/eval/$A.jsonl
  python - $A <<'P'
import sys
from pathlib import Path
from viewshift.evaluate import load_episodes
from viewshift.stats import wilson
e = load_episodes(Path(f"/kaggle/working/eval/{sys.argv[1]}.jsonl"))
assert {x["n_action_steps"] for x in e} == {10}
s = sum(x["success"] for x in e)
print(sys.argv[1], "base view, replan every 10:", s, "/", len(e), "95% CI", wilson(s, len(e)))
print("per task", [sum(x["success"] for x in e if x["task_id"] == t) for t in range(10)])
P
  grep -h 's/episode' $OUT/logs/eval_$A.*.log | tail -2
done
