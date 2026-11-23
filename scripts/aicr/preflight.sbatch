#!/bin/bash
# Plan section 8 step 0: 5-minute b200-devel pre-flight. Run once, after `wandb login`, before any real job.
#
#   sbatch scripts/aicr/preflight.sbatch
#
# Checks (all must pass, nonzero exit otherwise; each prints PASS/FAIL):
#   1 torch sm_100: torch >= 2.7, a bf16 matmul on every GPU, 'sm_100' in torch.cuda.get_arch_list()
#   2 NCCL: all-reduce sanity across the 2 GPUs (torchrun, value check)
#   3 W&B online: authenticated login + a real run (project $WANDB_PROJECT, group preflight) is created and finished
#   4 checkpoint write/kill/resume: a child writes an atomic checkpoint every 0.5 s, is SIGKILLed mid-run, a second
#     process loads the latest one and must see a consistent (step, cursor, sha) tuple
#   5 /work: write a 64 MB file via the mirror recipe (rsync + sha256), read it back, compare; free space >= MIN_WORK_FREE_GB (70)
#   6 /scratch free space and HF snapshot presence (meta-llama/Llama-3.2-1B-Instruct, offline)
#SBATCH --job-name=preflight
#SBATCH --partition=b200-devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/%u/specdec_af_llama/logs/%x-%j.out
#SBATCH --error=/scratch/%u/specdec_af_llama/logs/%x-%j.err
#SBATCH --no-requeue
set -uo pipefail   # no -e: run every check, then report

SDAF_REPO="${SDAF_REPO:-$HOME/SDAF}"
MIN_WORK_FREE_GB="${MIN_WORK_FREE_GB:-70}"
# shellcheck disable=SC1091
source "$SDAF_REPO/scripts/aicr/aicr_env.sh" || exit 1
P="$SDAF_ROOT/preflight_${SLURM_JOB_ID:-local}"; mkdir -p "$P"
FAIL=0
ok()   { echo "PASS: $*"; }
bad()  { echo "FAIL: $*" >&2; FAIL=1; }

# 1 --- torch / sm_100
python - <<'PY' && ok "torch sm_100 + bf16 matmul" || bad "torch sm_100 check"
import torch, sys
v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
assert v >= (2, 7), f"torch {torch.__version__} < 2.7"
assert torch.cuda.device_count() >= 2, "need 2 GPUs"
assert any("sm_100" in a for a in torch.cuda.get_arch_list()), torch.cuda.get_arch_list()
for i in range(torch.cuda.device_count()):
    a = torch.randn(512, 512, device=f"cuda:{i}", dtype=torch.bfloat16)
    assert torch.isfinite((a @ a).float()).all()
print("torch", torch.__version__, "arch", torch.cuda.get_arch_list())
PY

# 2 --- NCCL all-reduce over 2 GPUs
cat > "$P/allreduce.py" <<'PY'
import os, torch, torch.distributed as dist
dist.init_process_group("nccl")
r, w = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
x = torch.full((1 << 20,), float(r + 1), device="cuda")
dist.all_reduce(x)
expect = w * (w + 1) / 2
assert torch.allclose(x, torch.full_like(x, expect)), (x[0].item(), expect)
if r == 0:
    print("allreduce ok, world", w)
dist.destroy_process_group()
PY
torchrun --standalone --nproc_per_node=2 "$P/allreduce.py" && ok "NCCL all-reduce x2 GPU" || bad "NCCL all-reduce"

# 3 --- W&B online
if aicr_wandb_check; then
  WANDB_RUN_GROUP=preflight python - <<'PY' && ok "W&B online run created" || bad "W&B run creation"
import os, wandb
r = wandb.init(project=os.environ["WANDB_PROJECT"], group="preflight", name=f"preflight-{os.environ.get('SLURM_JOB_ID','local')}",
               mode="online", settings=wandb.Settings(init_timeout=120))
for i in range(5):
    wandb.log({"preflight/x": i})
url = r.url
r.finish()
print("wandb run:", url)
assert url, "no run URL (offline?)"
PY
else
  bad "W&B credentials / login"
fi

# 4 --- checkpoint kill / resume (atomic write: tmp + fsync + rename)
cat > "$P/ckpt.py" <<'PY'
import hashlib, json, os, sys, time, torch
d, mode = sys.argv[1], sys.argv[2]
path = os.path.join(d, "resume.pt")
def sha(t): return hashlib.sha256(t.numpy().tobytes()).hexdigest()
if mode == "write":
    step = 0
    while True:
        step += 1
        t = torch.full((1 << 18,), float(step))
        obj = {"step": step, "cursor": step * 7, "sha": sha(t), "t": t}
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            torch.save(obj, f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
        time.sleep(0.05)
else:
    o = torch.load(path)
    assert o["cursor"] == o["step"] * 7 and o["sha"] == sha(o["t"]), "inconsistent checkpoint after kill"
    print("resumed from step", o["step"])
PY
python "$P/ckpt.py" "$P" write & CP=$!
sleep 4; kill -9 "$CP" 2>/dev/null; wait "$CP" 2>/dev/null
[[ -f "$P/resume.pt" ]] && python "$P/ckpt.py" "$P" resume && ok "checkpoint kill/resume consistent" || bad "checkpoint kill/resume"

# 5 --- /work mirror recipe + free space
W="$SDAF_WORK_MIRROR"
if mkdir -p "$W/.preflight" 2>/dev/null; then
  head -c 67108864 /dev/urandom > "$P/blob.bin"
  A="$(sha256sum "$P/blob.bin" | cut -d' ' -f1)"
  rsync -a "$P/blob.bin" "$W/.preflight/blob.bin" && B="$(sha256sum "$W/.preflight/blob.bin" | cut -d' ' -f1)"
  [[ "${A}" == "${B:-x}" ]] && ok "/work write + sha256 verify ($W)" || bad "/work sha256 mismatch"
  rm -rf "$W/.preflight"
  FREE_GB=$(df -P -BG "$W" | awk 'NR==2{gsub("G","",$4); print $4}')
  (( FREE_GB >= MIN_WORK_FREE_GB )) && ok "/work free ${FREE_GB} GB >= ${MIN_WORK_FREE_GB}" || bad "/work free ${FREE_GB} GB < ${MIN_WORK_FREE_GB} (ask Irene/Nadim before using it)"
else
  bad "cannot create $W (project dir not writable?)"
fi

# 6 --- scratch + HF snapshot
SFREE=$(df -P -BG "/scratch/$USER" | awk 'NR==2{gsub("G","",$4); print $4}')
(( SFREE >= 500 )) && ok "scratch free ${SFREE} GB" || bad "scratch free only ${SFREE} GB"
python - <<'PY' && ok "Llama-3.2-1B snapshot in offline HF cache" || bad "Llama-3.2-1B snapshot missing (setup_env.sh should download it)"
from huggingface_hub import snapshot_download
p = snapshot_download("meta-llama/Llama-3.2-1B-Instruct", local_files_only=True)
print("snapshot", p)
PY

rm -rf "$P"
(( FAIL == 0 )) && { echo "PREFLIGHT: ALL PASS"; exit 0; } || { echo "PREFLIGHT: FAILED" >&2; exit 1; }
