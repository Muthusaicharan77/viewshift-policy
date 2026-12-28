# Task 9, Diffusion Policy part 2 of 2: resume D1 and D2 from part 1's 30,000-step checkpoints
# (notebook viewshift-policy-29-train-d1-d2-part1) to 60,000 steps. The data paths and output
# directories are the same as in part 1, because the saved train_config.json names them.
# Evaluation follows in scripts/29_eval_D1_D2.sh.
OUT=/kaggle/working; mkdir -p $OUT/logs
SRC=$(dirname "$(find /kaggle/input -type d -name libero_spatial_TRAIN1 | head -1)")
mkdir /tmp/data
for D in TRAIN1 TRAIN5; do cp -r "$SRC/libero_spatial_$D" /tmp/data/; done
chmod -R u+w /tmp/data
python -m viewshift.task_input /tmp/data/libero_spatial_TRAIN1 /tmp/data/libero_spatial_TRAIN5
for A in D1 D2; do
  CK=$(find /kaggle/input -type d -path "*$A/030000" | head -1)
  [ -n "$CK" ] || { echo "no $A 030000 checkpoint attached"; exit 1; }
  mkdir -p /tmp/$A/checkpoints && cp -r "$CK" /tmp/$A/checkpoints/030000
  chmod -R u+w /tmp/$A && ln -s 030000 /tmp/$A/checkpoints/last
done
train() { CUDA_VISIBLE_DEVICES=$1 python -m viewshift.train --arm $2 --data /tmp/data \
            --out /tmp/$2 --resume --extra=--num_workers=2 --extra=--save_freq=30000 \
            > $OUT/logs/train_$2.log 2>&1; }
train 0 D1 & P1=$!; train 1 D2 & P2=$!
FAIL=0
wait $P1 || { FAIL=1; tail -40 $OUT/logs/train_D1.log; }
wait $P2 || { FAIL=1; tail -40 $OUT/logs/train_D2.log; }
for A in D1 D2; do
  [ "$(readlink /tmp/$A/checkpoints/last)" = 060000 ] || { echo "$A did not reach 60000"; FAIL=1; }
  mkdir -p $OUT/$A && cp -rL /tmp/$A/checkpoints/last $OUT/$A/last || FAIL=1
  tr '\r' '\n' < $OUT/logs/train_$A.log | grep -oE 'step:[0-9]+K? smpl.*' | sed -n '1p;$p' | cut -c1-200
done
[ $FAIL = 0 ] || exit 1
