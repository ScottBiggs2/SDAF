#!/bin/bash
# [GENERATED from chain.sh by a text substitution (see git log): devel-sized REHEARSAL of the self-chain.] Same logic, but
# b200-devel / 2 GPU / 1 h and no --exclusive, so the chain mechanics (link exit -> afterany successor -> RESUME=auto ->
# no stray milestones -> /work mirror -> final.pt cancels the pending successor) can be tested without a fullnode.
#   NPROC=2 MAX_WALL_MINUTES=2 CHAIN_LEFT=4 N_STEPS=6000 STAGE=vae RUN_NAME=rehearsal_vae AICR_WANDB=online \
#     WANDB_PROJECT=specdec-af-rehearsal sbatch -J rehearsal scripts/aicr/chain_devel.sh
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
#SBATCH --job-name=chaindev
#SBATCH --partition=b200-devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=28
#SBATCH --mem=300G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/specdec_af_llama/logs/%x-%j.out
#SBATCH --error=/scratch/%u/specdec_af_llama/logs/%x-%j.err
#SBATCH --no-requeue
set -euo pipefail

STAGE="${STAGE:?set STAGE=vae|dit}"
RUN_NAME="${RUN_NAME:?set RUN_NAME}"
CHAIN_LEFT="${CHAIN_LEFT:-3}"
SDAF_REPO="${SDAF_REPO:-$HOME/SDAF}"
export MAX_WALL_MINUTES="${MAX_WALL_MINUTES:-1400}"
export RESUME="${RESUME:-auto}"

# shellcheck disable=SC1091
source "$SDAF_REPO/scripts/aicr/aicr_env.sh"
RUN_DIR="$(aicr_run_dir "$STAGE" "$RUN_NAME")"
FINAL="$RUN_DIR/checkpoints/final.pt"
JOB="${SLURM_JOB_ID:-DRYJOB}"
JNAME="${SLURM_JOB_NAME:-chain-$RUN_NAME}"
echo "chain: stage=$STAGE run=$RUN_NAME link_job=$JOB CHAIN_LEFT=$CHAIN_LEFT"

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

SB_ARGS=(--parsable --export=ALL -J "$JNAME" --dependency="afterany:$JOB")
[[ -n "${AICR_PARTITION:-}" ]] && SB_ARGS+=(-p "$AICR_PARTITION")
[[ -n "${AICR_QOS:-}" ]] && SB_ARGS+=(--qos "$AICR_QOS")

NEXT=""
if (( CHAIN_LEFT > 1 )); then
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "[dry] CHAIN_LEFT=$((CHAIN_LEFT - 1)) sbatch ${SB_ARGS[*]} $SDAF_REPO/scripts/aicr/chain_devel.sh"
  else
    # slurmctld sometimes answers "Unexpected message received": retry; a failed submit never stops training
    # (the run is resumable by hand: resubmit chain.sh with the same RUN_NAME).
    for attempt in 1 2 3 4 5 6; do
      if NEXT=$(CHAIN_LEFT=$((CHAIN_LEFT - 1)) sbatch "${SB_ARGS[@]}" "$SDAF_REPO/scripts/aicr/chain_devel.sh" 2>&1); then break; fi
      echo "chain: successor submit attempt $attempt failed: $NEXT"; NEXT=""; sleep 30
    done
  fi
  echo "chain: queued successor ${NEXT:-NONE} (CHAIN_LEFT=$((CHAIN_LEFT - 1)))"
else
  echo "chain: CHAIN_LEFT exhausted; no successor queued"
fi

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
