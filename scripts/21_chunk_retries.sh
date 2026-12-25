# A1 with chunk 20 and with chunk 100 (the two planned retries below the 70% gate), then the same
# 100 base-view episodes for each, then which bowl the chunk-50 A1 lifts on tasks 7 and 9.
OUT=/kaggle/working; mkdir -p $OUT/logs $OUT/eval
SRC=$(dirname "$(find /kaggle/input -type d -name libero_spatial_TRAIN1 | head -1)")
A1=$(find /kaggle/input -type d -path '*A1/last/pretrained_model' | head -1)
[ -n "$A1" ] || { echo "no A1 checkpoint attached"; exit 1; }
mkdir /tmp/data && cp -r "$SRC/libero_spatial_TRAIN1" /tmp/data/
train() { CUDA_VISIBLE_DEVICES=$1 python -m viewshift.train --arm A1 --data /tmp/data \
            --out /tmp/A1_c$2 --extra=--num_workers=2 --extra=--policy.chunk_size=$2 \
            --extra=--policy.n_action_steps=$2 > $OUT/logs/train_A1_c$2.log 2>&1; }
train 0 20 & P1=$!; train 1 100 & P2=$!
FAIL=0
wait $P1 || { FAIL=1; tail -n 40 $OUT/logs/train_A1_c20.log; }
wait $P2 || { FAIL=1; tail -n 40 $OUT/logs/train_A1_c100.log; }
for C in 20 100; do
  mkdir -p $OUT/A1_c$C && cp -rL /tmp/A1_c$C/checkpoints/last $OUT/A1_c$C/last || FAIL=1
done
[ $FAIL = 0 ] || exit 1

for C in 20 100; do
  PIDS=()
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$((i % 2)) python -m viewshift.evaluate --arm A1_c$C --views "0,0" \
      --ckpt $OUT/A1_c$C/last/pretrained_model --shard $i/4 --out $OUT/eval/A1_c$C.$i.jsonl \
      > $OUT/logs/eval_A1_c$C.$i.log 2>&1 & PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait $p || { tail -n 30 $OUT/logs/eval_A1_c$C.*.log; exit 1; }; done
  cat $OUT/eval/A1_c$C.?.jsonl > $OUT/eval/A1_c$C.jsonl
  python - $C <<'P'
import sys
from pathlib import Path
from viewshift.evaluate import load_episodes
from viewshift.stats import wilson
e = load_episodes(Path(f"/kaggle/working/eval/A1_c{sys.argv[1]}.jsonl"))
s = sum(x["success"] for x in e)
print("chunk", sys.argv[1], "base view", s, "/", len(e), "95% CI", wilson(s, len(e)))
P
done

cat > /tmp/which_bowl.py <<'P'
import json, sys
from pathlib import Path
from viewshift.gl import setup_gpu_egl
setup_gpu_egl()
from viewshift.camera import V
from viewshift.evaluate import run_episode, torch_policy_fn
from viewshift.libero_io import get_init_states, make_env, task_language
from viewshift.render import base_camera, observe
ckpt, task = Path(sys.argv[1]), int(sys.argv[2])
fn, env = torch_policy_fn(ckpt), make_env("libero_spatial", task)
env.reset()
base, inits = base_camera(env), get_init_states("libero_spatial", task)

class Watch:  # the policy, plus how high each bowl gets above where it started
    def reset(self, seed):
        fn.reset(seed); self.z0 = None; self.rise = [0.0, 0.0]
    def __call__(self, obs):
        o = observe(env)
        z = [float(o[f"akita_black_bowl_{k}_pos"][2]) for k in (1, 2)]
        self.z0 = self.z0 or z
        self.rise = [max(r, a - b) for r, a, b in zip(self.rise, z, self.z0)]
        return fn(obs)

w = Watch()
with open(f"/kaggle/working/eval/which_bowl_{task}.jsonl", "w") as f:
    for i in range(10):
        r = run_episode(env, w, V(0, 0), base, inits[i], 240, task=task_language("libero_spatial", task))
        f.write(json.dumps({"task_id": task, "init_id": i, **r, "target_rise_m": w.rise[0],
                            "other_rise_m": w.rise[1]}) + "\n")
env.close()
P
CUDA_VISIBLE_DEVICES=0 python /tmp/which_bowl.py "$A1" 7 > $OUT/logs/which_bowl_7.log 2>&1 & P1=$!
CUDA_VISIBLE_DEVICES=1 python /tmp/which_bowl.py "$A1" 9 > $OUT/logs/which_bowl_9.log 2>&1 & P2=$!
wait $P1 || tail -n 30 $OUT/logs/which_bowl_7.log
wait $P2 || tail -n 30 $OUT/logs/which_bowl_9.log
cat $OUT/eval/which_bowl_?.jsonl
