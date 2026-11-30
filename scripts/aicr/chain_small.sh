#!/bin/bash
# [GENERATED from chain.sh by text substitution: SMALL-ALLOCATION chain, default 1 x H200 for 8 h on Explorer `multigpu`.]
# Elastic: with GLOBAL_BATCH / MICRO_BATCH set (see scripts/aicr/README.md) every link may have a different GPU count; NPROC defaults
# to the GPUs Slurm gives the link. Submit with scripts/explorer/submit_chain_small.sh (which sets the allocation shape and
# CHAIN_SBATCH_ARGS so the successors get the same shape). MAX_WALL_MINUTES default 465 = 8 h minus 15 min.
# Self-chaining 24 h training link for the VAE or a DiT. One link = one full B200 node (8 GPU, exclusive).
#
#   STAGE=vae RUN_NAME=vae_v3_main CONFIG=configs/llama1b.yaml N_STEPS=3910000 BETA_ANNEAL_STEPS=1500000 \
#     CHAIN_LEFT=3 sbatch -J vae-main scripts/aicr/chain.sh
#   STAGE=dit DIT_SIZE=L RUN_NAME=dit_L_plain VAE_CHECKPOINT=... N_STEPS=980000 \
#     CHAIN_LEFT=4 sbatch -J dit-L scripts/aicr/chain.sh
#
# Each link:
#   1. exits 0 at once if <run>/checkpoints/final.pt exists (run complete) or a STOP_CHAIN file exists
#      ($SDAF_OUT/STOP_CHAIN stops every chain; $RUN_DIR/STOP_CHAIN stops this run);
#   2. queues its successor (afterany:<this job>) BEFORE training starts, so a node failure, OOM or
#      timeout still continues the chain (CHAIN_LEFT-1; none queued when CHAIN_LEFT<=1);
#   3. trains with RESUME=auto, MAX_WALL_MINUTES=1400 (of 1440): the trainer writes a resume checkpoint and
#      exits 0 about 40 min before the wall; the epilogue (in _train_core.sh) then mirrors to /work and
#      runs the `wandb sync` fallback;
#   4. a link that FAILS within 10 min (config/W&B/import error) writes STOP_CHAIN so the chain does not
#      burn nodes in a crash loop; a finished run cancels its own pending successor.
# --no-requeue: requeue would restart the same link with stale state; the chain does the restart.
# Partition/QOS override at submit time if b200-fullnode is a QOS: sbatch -p b200-batch --qos=b200-fullnode ...
# (propagated to successors via AICR_PARTITION / AICR_QOS, which are also exported by submit_all.sh).
#SBATCH --job-name=chainsm
#SBATCH --partition=multigpu
#SBATCH --account=a.paul
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/specdec_af_llama_full/logs/%x-%j.out
#SBATCH --error=/scratch/%u/specdec_af_llama_full/logs/%x-%j.err
#SBATCH --no-requeue
set -euo pipefail
LINK_T0=$(date +%s)

STAGE="${STAGE:?set STAGE=vae|dit}"
RUN_NAME="${RUN_NAME:?set RUN_NAME}"
CHAIN_LEFT="${CHAIN_LEFT:-3}"
SDAF_REPO="${SDAF_REPO:-$HOME/SDAF}"
export MAX_WALL_MINUTES="${MAX_WALL_MINUTES:-465}"
export RESUME="${RESUME:-auto}"

# shellcheck disable=SC1091
source "$SDAF_REPO/scripts/aicr/aicr_env.sh"
RUN_DIR="$(aicr_run_dir "$STAGE" "$RUN_NAME")"
FINAL="$RUN_DIR/checkpoints/final.pt"
JOB="${SLURM_JOB_ID:-DRYJOB}"
JNAME="${SLURM_JOB_NAME:-chain-$RUN_NAME}"
echo "chain: stage=$STAGE run=$RUN_NAME link_job=$JOB CHAIN_LEFT=$CHAIN_LEFT"

# Launch overrides: the config of a PENDING link can still be changed without losing its queue slot.
#   link 1 : sources $SDAF_OUT/launch/$RUN_NAME.env if it exists (plain VAR=value lines: N_STEPS, BETA_ANNEAL_STEPS, LR,
#            BATCH_SIZE, SEED, CONFIG, ...) and records the values it actually used in $RUN_DIR/launch_effective.env;
#   links 2+: source launch_effective.env INSTEAD, so every link of one run (and its cosine/beta schedule) uses identical values.
# configs/llama1b.yaml (read by the trainer at start) is likewise whatever is in ~/SDAF when the link starts.
OVR="$SDAF_OUT/launch/$RUN_NAME.env"; EFF="$RUN_DIR/launch_effective.env"
if [[ -f "$EFF" ]]; then
  echo "chain: using recorded launch values $EFF"; set -a; source "$EFF"; set +a
elif [[ -f "$OVR" ]]; then
  echo "chain: applying launch overrides $OVR"; set -a; source "$OVR"; set +a
  if [[ "${DRY_RUN:-0}" != "1" ]]; then mkdir -p "$RUN_DIR" && cp "$OVR" "$EFF"; fi
fi
[[ -f "$OVR" || -f "$EFF" ]] && grep -v '^#' "${EFF:-$OVR}" 2>/dev/null | grep -v '^$' | sed 's/^/chain:   /' || true

# Optional ON_DONE_CMD: a shell command run ONCE (marker file) when final.pt exists, e.g. to launch the
# downstream stage (submit_all.sh uses it so export/evals/DiTs start exactly when the VAE completes, no
# matter how many links it took). Failure is logged, never fatal.
fire_on_done() {
  [[ -n "${ON_DONE_CMD:-}" && -f "$FINAL" && ! -f "$RUN_DIR/ON_DONE_FIRED" ]] || return 0
  echo "chain: firing ON_DONE_CMD: $ON_DONE_CMD"
  if [[ "${DRY_RUN:-0}" == "1" ]]; then echo "[dry] not run"; return 0; fi
  date > "$RUN_DIR/ON_DONE_FIRED"
  bash -c "$ON_DONE_CMD" || echo "WARN: ON_DONE_CMD failed (marker kept; run it by hand)" >&2
  return 0
}

if [[ -f "$FINAL" ]]; then echo "chain: $FINAL exists; run complete, nothing to do"; fire_on_done; exit 0; fi
if [[ -f "$SDAF_OUT/STOP_CHAIN" || -f "$RUN_DIR/STOP_CHAIN" ]]; then
  echo "chain: STOP_CHAIN present; exiting without training"; exit 0
fi

# Multi-shape seeds: several copies of link 1 (different GPU types / partitions) can be queued for the same run; the first to start
# takes the lock, cancels its siblings (ids in $SDAF_OUT/launch/<run>.seeds) and runs. A duplicate that starts while another link is
# active exits at once (before queueing a successor), so one run never has two live chains or two trainers.
LOCK="$RUN_DIR/ACTIVE_LINK"; SEEDS="$SDAF_OUT/launch/$RUN_NAME.seeds"
if [[ "${DRY_RUN:-0}" != "1" ]]; then
  mkdir -p "$RUN_DIR"
  if [[ -f "$LOCK" && "$(cat "$LOCK")" != "$JOB" ]] && squeue -h -j "$(cat "$LOCK")" -t R,CG 2>/dev/null | grep -q .; then
    echo "chain: link $(cat "$LOCK") is active for $RUN_NAME; this duplicate exits"; exit 0
  fi
  echo "$JOB" > "$LOCK"; trap 'rm -f "$LOCK"' EXIT
  if [[ -f "$SEEDS" ]]; then
    for sib in $(cat "$SEEDS"); do [[ "$sib" != "$JOB" ]] && scancel "$sib" 2>/dev/null && echo "chain: cancelled sibling seed $sib"; done
    mv "$SEEDS" "$SEEDS.used" 2>/dev/null || true
  fi
fi

SB_ARGS=(--parsable --export=ALL -J "$JNAME" --dependency="afterany:$JOB")
[[ -n "${AICR_PARTITION:-}" ]] && SB_ARGS+=(-p "$AICR_PARTITION")
[[ -n "${AICR_QOS:-}" ]] && SB_ARGS+=(--qos "$AICR_QOS")
# successors repeat the exact allocation shape of this link (partition / GPUs / time), e.g. "-p gpu --gres=gpu:a100:1 --time=08:00:00"
# shellcheck disable=SC2206
[[ -n "${CHAIN_SBATCH_ARGS:-}" ]] && SB_ARGS+=(${CHAIN_SBATCH_ARGS})

NEXT=""
if (( CHAIN_LEFT > 1 )); then
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "[dry] CHAIN_LEFT=$((CHAIN_LEFT - 1)) sbatch ${SB_ARGS[*]} $SDAF_REPO/scripts/aicr/chain_small.sh"
  else
    # slurmctld sometimes answers "Unexpected message received": retry; a failed submit never stops training
    # (the run is resumable by hand: resubmit chain.sh with the same RUN_NAME).
    for attempt in 1 2 3 4 5 6; do
      if NEXT=$(CHAIN_LEFT=$((CHAIN_LEFT - 1)) sbatch "${SB_ARGS[@]}" "$SDAF_REPO/scripts/aicr/chain_small.sh" 2>&1); then break; fi
      echo "chain: successor submit attempt $attempt failed: $NEXT"; NEXT=""; sleep 30
    done
  fi
  echo "chain: queued successor ${NEXT:-NONE} (CHAIN_LEFT=$((CHAIN_LEFT - 1)))"
else
  echo "chain: CHAIN_LEFT exhausted; no successor queued"
fi

# One-time data prologue (full-corpus tokenization + cache on this node); idempotent, a no-op once the data exist.
if [[ "${DRY_RUN:-0}" != "1" && -f "$SDAF_REPO/scripts/explorer/prep_full_data.sh" ]]; then
  bash "$SDAF_REPO/scripts/explorer/prep_full_data.sh" || { echo "chain: data prologue FAILED" >&2; exit 5; }
fi
# The trainer's wall budget counts from ITS start: take what the prologue used off this link's budget.
LINK_ELAPSED_MIN=$(( ($(date +%s) - LINK_T0) / 60 ))
export MAX_WALL_MINUTES=$(( MAX_WALL_MINUTES - LINK_ELAPSED_MIN )); (( MAX_WALL_MINUTES < 10 )) && MAX_WALL_MINUTES=10
echo "chain: link budget: MAX_WALL_MINUTES=$MAX_WALL_MINUTES (prologue used ${LINK_ELAPSED_MIN} min)"

T0=$(date +%s)
set +e
bash "$SDAF_REPO/scripts/aicr/_train_core.sh"
RC=$?
set -e
ELAPSED=$(( $(date +%s) - T0 ))
echo "chain: training rc=$RC elapsed=${ELAPSED}s"

if [[ "${DRY_RUN:-0}" == "1" ]]; then exit "$RC"; fi

if [[ -f "$FINAL" ]]; then
  echo "chain: final.pt written; run complete"
  if [[ -n "$NEXT" ]] && scancel "$NEXT" 2>/dev/null; then echo "chain: cancelled pending successor $NEXT"; fi
  fire_on_done
elif (( RC != 0 && ELAPSED < 600 )); then
  echo "chain: link failed after ${ELAPSED}s (< 10 min): treating as a config/environment error, writing STOP_CHAIN" >&2
  mkdir -p "$RUN_DIR" && date > "$RUN_DIR/STOP_CHAIN"
  [[ -n "$NEXT" ]] && scancel "$NEXT" 2>/dev/null
fi
exit "$RC"
