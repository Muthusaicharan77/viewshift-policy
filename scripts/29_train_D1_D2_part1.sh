# Task 9, Diffusion Policy part 1 of 2: D1 (TRAIN1) and D2 (TRAIN5, no encoder: A5 did not beat A4),
# one per GPU, with the task input. 60k steps take about 15.7 h on a T4, over one session, so the
# run is told the full 60,000 steps (the cosine schedule spans the whole run) and stopped once the
# 30,000-step checkpoint is saved. Part 2 resumes from it (scripts/29_train_D1_D2_part2.sh).
OUT=/kaggle/working; mkdir -p $OUT/logs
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
            --out /tmp/$2 --stop-at 30000 --extra=--num_workers=2 --extra=--save_freq=30000 \
            > $OUT/logs/train_$2.log 2>&1; }
train 0 D1 & P1=$!; train 1 D2 & P2=$!
FAIL=0
wait $P1 || { FAIL=1; tail -40 $OUT/logs/train_D1.log; }
wait $P2 || { FAIL=1; tail -40 $OUT/logs/train_D2.log; }
for A in D1 D2; do
  mkdir -p $OUT/$A && cp -r /tmp/$A/checkpoints/030000 $OUT/$A/030000 || FAIL=1
  tr '\r' '\n' < $OUT/logs/train_$A.log | grep -oE 'step:[0-9]+K? smpl.*' | sed -n '1p;5p;$p' | cut -c1-200
  grep -h 'stopped at checkpoint' $OUT/logs/train_$A.log
done
du -sh $OUT/D1 $OUT/D2
[ $FAIL = 0 ] || exit 1
