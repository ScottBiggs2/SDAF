#!/bin/bash
# Orchestrator: emits the sbatch dependency graph for the whole Llama-3.2-1B pipeline.
# DRY_RUN=1 (DEFAULT) only prints the exact commands; DRY_RUN=0 submits them (run on the AICR login node).
#
#   bash scripts/aicr/submit_all.sh                         # print the whole graph (phase 'all')
#   DRY_RUN=0 bash scripts/aicr/submit_all.sh               # submit it
#   PHASE=vae_only DRY_RUN=0 bash scripts/aicr/submit_all.sh   # just the VAE chain, no deps, not held
#   PHASE=post_vae DRY_RUN=0 bash scripts/aicr/submit_all.sh   # (fired automatically by the VAE chain's ON_DONE_CMD)
#
# Graph (arrows = dependency):
#   preflight ----------------------------------+
#   tokenize (cpu / small asks) --afterok--------+--> gates (devel_smoke)
#   gates --afterok--> capacity sweep (fullnode)
#   sweep --afterok--> VAE chain (fullnode, 24 h links, HELD by default: set the winning arm + N_STEPS, then
#                      `scontrol release <jobid>`)
#   VAE final.pt  --ON_DONE_CMD (phase post_vae)--> { VAE eval node (export + E1/E2 evals, 8 procs),
#                                                     DiT-L chain  ||  DiT-B chain }   (matched pair, same seed)
#   DiT-L final.pt --ON_DONE_CMD (phase post_dit_L)--> DiT-L eval node ;  likewise DiT-B (post_dit_B)
# Downstream stages hang off the chain's final.pt (ON_DONE_CMD) rather than a Slurm dependency on one link,
# because the number of links a stage needs is not known in advance.
#
# Knobs (env):  DRY_RUN(1)  PHASE(all|post_vae|post_dit_L|post_dit_B)  CONFIG(configs/llama1b.yaml)
#   VAE_RUN(vae_v3_main) VAE_STEPS(3910000) VAE_BETA_ANNEAL(40% of VAE_STEPS) VAE_LINKS(3) VAE_HOLD(1)
#   DIT_STEPS(980000) DITL_RUN(dit_L_plain) DITB_RUN(dit_B_plain) DITL_LINKS(4) DITB_LINKS(3) SEED(0) BATCH_SIZE(unset)
#   TOKENIZE_SCRIPT(scripts/aicr/tokenize.sbatch)  SWEEP_ARMS(scripts/aicr/sweep_arms.txt)
#   AICR_PARTITION / AICR_QOS  (override b200-fullnode if it is actually a QOS: e.g. AICR_PARTITION=b200-batch AICR_QOS=b200-fullnode)
#   EXTRA_VAE_TASKS / EXTRA_DIT_TASKS  files of extra eval task lines (substitution, benchmarks, GLP measures) appended to the node jobs
set -euo pipefail

DRY_RUN="${DRY_RUN:-1}"
PHASE="${PHASE:-all}"
CONFIG="${CONFIG:-configs/llama1b.yaml}"
VAE_RUN="${VAE_RUN:-vae_v3_main}"
VAE_STEPS="${VAE_STEPS:-2343750}"        # 1.2B positions x 16 blocks / 8192 (11-24: one 24 h link)
VAE_BETA_ANNEAL="${VAE_BETA_ANNEAL:-$((VAE_STEPS * 2 / 5))}"
VAE_LINKS="${VAE_LINKS:-2}"                # 2nd link = insurance only
VAE_HOLD="${VAE_HOLD:-1}"
DIT_STEPS="${DIT_STEPS:-122070}"          # 0.5B positions at global batch 4096
DITL_RUN="${DITL_RUN:-dit_L_plain}"
DITB_RUN="${DITB_RUN:-dit_B_plain}"
DITL_LINKS="${DITL_LINKS:-2}"
DITB_LINKS="${DITB_LINKS:-2}"
BATCH_SIZE_DIT="${BATCH_SIZE_DIT:-512}"    # PER RANK (global 4096)
LR_L="${LR_L:-7e-5}"; LR_B="${LR_B:-1e-4}"  # config values, unvalidated at 4x batch
SEED="${SEED:-0}"
SDAF_REPO="${SDAF_REPO:-$HOME/SDAF}"
A="$SDAF_REPO/scripts/aicr"
TOKENIZE_SCRIPT="${TOKENIZE_SCRIPT:-$A/tokenize.sbatch}"
SWEEP_ARMS="${SWEEP_ARMS:-$A/sweep_arms.txt}"
# shellcheck disable=SC1091
DRY_RUN=1 source "$SDAF_REPO/scripts/aicr/aicr_env.sh" >/dev/null 2>&1 || true   # path variables only
: "${SDAF_OUT:=/scratch/${USER:-$(id -un)}/specdec_af_llama/outputs}"
VAE_FINAL="$SDAF_OUT/train/$VAE_RUN/checkpoints/final.pt"
TASKS_DIR="${SDAF_ROOT:-/scratch/$USER/specdec_af_llama}/tasks"
SELF="bash $SDAF_REPO/scripts/aicr/submit_all.sh"

QARGS=()
[[ -n "${AICR_PARTITION:-}" ]] && { QARGS+=(-p "$AICR_PARTITION"); export AICR_PARTITION; }
[[ -n "${AICR_QOS:-}" ]] && { QARGS+=(--qos "$AICR_QOS"); export AICR_QOS; }

ENVV=(SDAF_SUBMIT=1)   # per-submission environment, consumed (and reset) by submit()
say() { printf '%s\n' "$*"; }

# submit <VAR> <sbatch args...>; sets $VAR to the job id (or to the literal "$VAR" in dry-run, for display).
submit() {
  local var="$1"; shift
  local pretty
  pretty="$(printf '%q ' "${ENVV[@]}" | sed 's/^SDAF_SUBMIT=1 //')"
  if [[ "$DRY_RUN" == "1" ]]; then
    say "$var=\$(${pretty:+env $pretty}sbatch --parsable ${QARGS[*]:-} $*)"
    printf -v "$var" '%s' "\$$var"
  else
    local id
    id="$(env "${ENVV[@]}" sbatch --parsable ${QARGS[@]+"${QARGS[@]}"} "$@")"
    id="${id%%;*}"
    say "submitted $var=$id : $*"
    printf -v "$var" '%s' "$id"
  fi
  ENVV=(SDAF_SUBMIT=1)
}
write_tasks() {  # write_tasks <file> ; stdin = lines
  if [[ "$DRY_RUN" == "1" ]]; then say "# tasks file $1:"; sed 's/^/#   /'; else mkdir -p "$(dirname "$1")"; cat > "$1"; say "wrote $1"; fi
}
append_extra() { [[ -n "${1:-}" && -f "$1" ]] && cat "$1" || true; }

phase_all() {
  say "# --- 0. pre-flight (devel; needs 'wandb login' done once) ---"
  submit J_PRE "$A/preflight.sbatch"
  say "# --- 1+2. phase0 (one whole-node job): tokenize 8B tok -> merge -> caches -> gates (audit, parity, bench, smokes) ---"
  say "# (the cpu partition is saturated, so tokenization runs on the node's 112 CPUs; tokenize_submit.sh stays as a fallback)"
  submit J_GATES --dependency=afterok:"$J_PRE" "$A/phase0_node.sbatch"
  say "# [REVIEW] read gate JSONs; fix n_steps / loss weights / batch before the sweep results are used"
  say "# --- 3. VAE capacity sweep (4 arms x 2 GPU, one fullnode job) ---"
  ENVV+=(ARMS_FILE="$SWEEP_ARMS" N_STEPS=30000 SEED="$SEED")
  submit J_SWEEP --dependency=afterok:"$J_GATES" "$A/capacity_sweep.sbatch"
  say "# [REVIEW] pick the winning arm -> CONFIG for the main run, then release the held VAE chain"
  say "# --- 4. VAE main run: self-chained 24 h links; on completion it fires phase post_vae ---"
  ENVV+=(STAGE=vae RUN_NAME="$VAE_RUN" CONFIG="$CONFIG" N_STEPS="$VAE_STEPS" BETA_ANNEAL_STEPS="$VAE_BETA_ANNEAL"
         CHAIN_LEFT="$VAE_LINKS" SEED="$SEED" ON_DONE_CMD="PHASE=post_vae DRY_RUN=0 $SELF")
  [[ -n "${BATCH_SIZE:-}" ]] && ENVV+=(BATCH_SIZE="$BATCH_SIZE")
  local hold=(); [[ "$VAE_HOLD" == "1" ]] && hold=(--hold)
  submit J_VAE --dependency=afterok:"$J_SWEEP" ${hold[@]+"${hold[@]}"} -J vae-main "$A/chain.sh"
  [[ "$VAE_HOLD" == "1" ]] && say "# release when ready:  scontrol release \$J_VAE   (later links inherit nothing held)"
  say "# post_vae (export, VAE evals, DiT-L || DiT-B) is submitted by the VAE chain when $VAE_FINAL appears"
}

# VAE main run only, no dependencies and NOT held: takes the earliest fullnode slot (the queue estimate depends on submit time).
phase_vae_only() {
  say "# --- VAE main run only (no sweep/gates dependency, not held); launch values can still be changed until it starts via"
  say "#     $SDAF_OUT/launch/$VAE_RUN.env (see chain.sh) ---"
  ENVV+=(STAGE=vae RUN_NAME="$VAE_RUN" CONFIG="$CONFIG" N_STEPS="$VAE_STEPS" BETA_ANNEAL_STEPS="$VAE_BETA_ANNEAL"
         CHAIN_LEFT="$VAE_LINKS" SEED="$SEED" ON_DONE_CMD="PHASE=post_vae DRY_RUN=0 $SELF")
  [[ -n "${BATCH_SIZE:-}" ]] && ENVV+=(BATCH_SIZE="$BATCH_SIZE")
  submit J_VAE -J vae-main "$A/chain.sh"
}

# Post phases run inside a finished chain link: drop the trainer env it exported so it cannot leak into new jobs.
scrub() {
  unset BATCH_SIZE LR N_STEPS BETA_ANNEAL_STEPS BETA_MAX FREE_BITS MODE GRAD_CLIP_NORM LR_WARMUP_STEPS \
        VAL_EVERY_STEPS CHECKPOINT_EVERY_STEPS EXTRA_TRAIN_ARGS RESUME ON_DONE_CMD DATA_SOURCE CHAIN_LEFT TASKS_FILE \
        DIT_SIZE EMA_DECAY LR_SCHEDULE PRECISION VAE_CHECKPOINT LATENTS_DIR
}

phase_post_vae() {
  scrub
  say "# --- 5. VAE eval node: export latents + E1/E2 evals, one GPU per task ---"
  { echo "python -m specdec_af.export_latents --checkpoint $VAE_FINAL --run-name $VAE_RUN --config $CONFIG"
    echo "python -m specdec_af.evaluate --checkpoint $VAE_FINAL --config $CONFIG --splits val --out $SDAF_OUT/eval/${VAE_RUN}_val"
    echo "python -m specdec_af.evaluate --checkpoint $VAE_FINAL --config $CONFIG --splits train --out $SDAF_OUT/eval/${VAE_RUN}_train"
    append_extra "${EXTRA_VAE_TASKS:-}"; } | write_tasks "$TASKS_DIR/vae_evals.txt"
  ENVV+=(TASKS_FILE="$TASKS_DIR/vae_evals.txt" EVAL_LABEL=vae)
  submit J_VEVAL "$A/eval_node.sbatch"
  say "# --- 6. DiT-L and DiT-B chains (matched pair: same VAE, seed, steps; run concurrently when nodes allow) ---"
  local sz run links
  for sz in L B; do
    if [[ "$sz" == L ]]; then run="$DITL_RUN"; links="$DITL_LINKS"; else run="$DITB_RUN"; links="$DITB_LINKS"; fi
    ENVV+=(STAGE=dit DIT_SIZE="$sz" RUN_NAME="$run" CONFIG="$CONFIG" VAE_CHECKPOINT="$VAE_FINAL" N_STEPS="$DIT_STEPS"
           OBJECTIVE=flow TERMINAL_LOGIT_KL=0.0 Z_SOURCE=mu TRAIN_HALF=all SEED="$SEED" CHAIN_LEFT="$links"
           ON_DONE_CMD="PHASE=post_dit_$sz DRY_RUN=0 $SELF")
    ENVV+=(BATCH_SIZE="$BATCH_SIZE_DIT" LR="$([[ "$sz" == L ]] && echo "$LR_L" || echo "$LR_B")")
    submit "J_DIT_$sz" -J "dit-$sz" "$A/chain.sh"
  done
}

phase_post_dit() {  # phase_post_dit <L|B>
  scrub
  local sz="$1" run ck
  if [[ "$sz" == L ]]; then run="$DITL_RUN"; else run="$DITB_RUN"; fi
  ck="$SDAF_OUT/ldm/$run/checkpoints/final.pt"
  say "# --- 7. DiT-$sz eval node (E3/E4/E5/E6 task lines; identical settings for B and L) ---"
  { echo "python -m specdec_af.ldm.evaluate_ldm suite --checkpoint $ck --split val --out $SDAF_OUT/eval/${run}_val"
    echo "python -m specdec_af.ldm.evaluate_ldm suite --checkpoint $ck --split train --out $SDAF_OUT/eval/${run}_train"
    append_extra "${EXTRA_DIT_TASKS:-}"; } | write_tasks "$TASKS_DIR/dit_${sz}_evals.txt"
  ENVV+=(TASKS_FILE="$TASKS_DIR/dit_${sz}_evals.txt" EVAL_LABEL="dit_$sz")
  submit "J_DEVAL_$sz" "$A/eval_node.sbatch"
}

say "# submit_all: DRY_RUN=$DRY_RUN PHASE=$PHASE CONFIG=$CONFIG"
case "$PHASE" in
  all)        say "mkdir -p /scratch/\$USER/specdec_af_llama/logs"
              [[ "$DRY_RUN" == "1" ]] || mkdir -p "/scratch/$USER/specdec_af_llama/logs"
              phase_all ;;
  vae_only)   [[ "$DRY_RUN" == "1" ]] || mkdir -p "/scratch/$USER/specdec_af_llama/logs" "$SDAF_OUT/launch"
              phase_vae_only ;;
  post_vae)   phase_post_vae ;;
  post_dit_L) phase_post_dit L ;;
  post_dit_B) phase_post_dit B ;;
  *) echo "unknown PHASE=$PHASE" >&2; exit 2 ;;
esac
[[ "$DRY_RUN" == "1" ]] && say "# (dry run: nothing submitted; DRY_RUN=0 to submit; PHASE=post_vae|post_dit_L|post_dit_B shows the downstream stages)"
exit 0
