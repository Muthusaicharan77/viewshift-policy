# As 20_train_A1_A4.sh, with the task number as an extra policy input (viewshift/task_input.py).
OUT=/kaggle/working; mkdir -p $OUT/logs $OUT/eval
pip install -q pytest==9.2.0
LIBERO_DATA=/tmp/libero python -m pytest -m sim -q tests/test_render.py tests/test_evaluate.py \
  > $OUT/logs/sim_tests.log 2>&1 || { tail -60 $OUT/logs/sim_tests.log; exit 1; }
tail -3 $OUT/logs/sim_tests.log
rm -r /tmp/libero

SRC=$(dirname "$(find /kaggle/input -type d -name libero_spatial_TRAIN1 | head -1)")
mkdir /tmp/data
for D in TRAIN1 TRAIN5; do cp -r "$SRC/libero_spatial_$D" /tmp/data/; done
chmod -R u+w /tmp/data
python -m viewshift.task_input /tmp/data/libero_spatial_TRAIN1 /tmp/data/libero_spatial_TRAIN5
train() { CUDA_VISIBLE_DEVICES=$1 python -m viewshift.train --arm $2 --data /tmp/data \
            --out /tmp/$2 --extra=--num_workers=2 > $OUT/logs/train_$2.log 2>&1; }
train 0 A1 & P1=$!; train 1 A4 & P2=$!
FAIL=0
wait $P1 || { FAIL=1; tail -40 $OUT/logs/train_A1.log; }
wait $P2 || { FAIL=1; tail -40 $OUT/logs/train_A4.log; }
# Keep the newest checkpoint of each arm, with its optimizer state so a cut run can resume.
for A in A1 A4; do
  mkdir -p $OUT/$A && cp -rL /tmp/$A/checkpoints/last $OUT/$A/last || FAIL=1
  grep -E 'step:' $OUT/logs/train_$A.log | sed -n '1p;5p;$p' | cut -c1-250
done
[ $FAIL = 0 ] || exit 1

for A in A1 A4; do
  PIDS=()
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$((i % 2)) python -m viewshift.evaluate --arm $A --views "0,0" \
      --ckpt $OUT/$A/last/pretrained_model --shard $i/4 --out $OUT/eval/$A.$i.jsonl \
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
s = sum(x["success"] for x in e)
print(sys.argv[1], "base view", s, "/", len(e), "95% CI", wilson(s, len(e)))
print("per task", [sum(x["success"] for x in e if x["task_id"] == t) for t in range(10)])
P
  grep -h 's/episode' $OUT/logs/eval_$A.*.log | tail -2
done
