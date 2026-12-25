# Reload the three datasets, then train A1 and A4 for 500 steps side by side (one T4 each) and
# resume A1 to step 600.
SRC=$(dirname "$(find /kaggle/input -type d -name libero_spatial_TRAIN1 | head -1)")
echo "data: $SRC"; cp -r "$SRC" /tmp/data
python - <<'P'
from lerobot.datasets.lerobot_dataset import LeRobotDataset as D
want = {"TRAIN1": (500, 62250), "TRAIN3": (1500, 186750), "TRAIN5": (2500, 311250)}
for n, w in want.items():
    d = D(repo_id=f"local/libero_spatial_{n}", root=f"/tmp/data/libero_spatial_{n}")
    assert (d.meta.total_episodes, d.meta.total_frames) == w, n
    for i in (0, len(d) // 2, len(d) - 1):
        x = d[i]
        for k in ("observation.images.front", "observation.images.wrist"):
            assert tuple(x[k].shape) == (3, 128, 128) and x[k].std() > 0.02, (n, i, k)
        assert tuple(x["observation.state"].shape) == (8,) and tuple(x["action"].shape) == (7,)
    print(n, "reload ok", w, flush=True)
P
OUT=/kaggle/working; mkdir -p $OUT/logs
run() { CUDA_VISIBLE_DEVICES=$1 python -m viewshift.train --arm $2 --data /tmp/data --out /tmp/$2 \
          --steps $3 --extra=--log_freq=50 --extra=--num_workers=2 $4 > $OUT/logs/$2_$3.log 2>&1; }
run 0 A1 500 & P1=$!; run 1 A4 500 & P2=$!
wait $P1 || { tail -40 $OUT/logs/A1_500.log; exit 1; }
wait $P2 || { tail -40 $OUT/logs/A4_500.log; exit 1; }
run 0 A1 600 --resume || { tail -40 $OUT/logs/A1_600.log; exit 1; }
grep -hE 'step:|smp/s' $OUT/logs/*.log | cut -c1-260
du -sh /tmp/A1/checkpoints/*
