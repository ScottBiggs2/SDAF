#!/bin/bash
# Submit the fidelity stages with dependencies (plan: llama1b_eval_plan_1202.md). Run on the AICR login node from ~/SDAF.
#
#   bash scripts/aicr/submit_fidelity.sh smoke     # sets (cpu) -> smoke (rtx-devel, 1 GPU)
#   bash scripts/aicr/submit_fidelity.sh main      # one rtx-batch 1-GPU job per set (+ sae_base), then decode
#
# Sizing (AICR rules): 1 GPU per job, honest --time; the RTX pool is separate from the b200 ceiling.
# TIME_* override the walltimes once the smoke timings are in (summary.md of the smoke run lists them).
set -euo pipefail
cd "${SDAF_REPO:-$HOME/SDAF}"
S=scripts/aicr/eval_fidelity.sbatch
what="${1:?smoke|main}"
dep() { [[ -n "${1:-}" ]] && echo "--dependency=afterok:$1" || true; }

if [[ "$what" == "smoke" ]]; then
  j_sets=$(sbatch --parsable --partition=cpu --cpus-per-task=2 --mem=56G --time=00:30:00 --job-name=fid-sets \
    --export=ALL,STAGE=sets $S)
  j_smoke=$(sbatch --parsable --partition=rtx-batch --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=00:30:00 --job-name=fid-smoke \
    $(dep "$j_sets") --export=ALL,STAGE=smoke $S)
  echo "sets $j_sets -> smoke $j_smoke"
  exit 0
fi

if [[ "$what" == "main" ]]; then
  # times from checks 2036837-9 (full 231 s / 16 docs, mlp 100 s / 16 docs, fd 38 s / 512 docs at these batch sizes) x ~1.4
  sb() { sbatch --parsable --partition=rtx-batch --gres=gpu:1 --cpus-per-task=4 --mem=48G "$@" $S; }
  ids=()
  for spec in "owt_glp:full:16:${TIME_OWT:-12:00:00}" "wikitext:full:8:${TIME_WT:-06:00:00}" \
              "val:core:8:${TIME_VAL:-04:00:00}" "lambada:core:16:${TIME_LAMBADA:-12:00:00}"; do
    IFS=: read -r set preset bs h m s <<< "$spec"
    j=$(sb --time="$h:$m:$s" --job-name="fid-$set" --export=ALL,STAGE=fidelity,SET=$set,PRESET=$preset,BATCH=$bs)
    echo "fidelity $set ($preset, batch $bs): $j"
    ids+=("$j")
  done
  for spec in "owt_glp:16:${TIME_MLP_OWT:-05:00:00}" "wikitext:8:${TIME_MLP_WT:-03:00:00}"; do
    IFS=: read -r set bs h m s <<< "$spec"
    echo "mlp $set: $(sb --time="$h:$m:$s" --job-name="fid-mlp-$set" --export=ALL,STAGE=mlp,SET=$set,BATCH=$bs)"
  done
  echo "sae_base: $(sb --time="${TIME_SAE_BASE:-03:00:00}" --job-name=fid-saebase --export=ALL,STAGE=sae_base,BATCH=16)"
  echo "sae_base p>=32: $(sb --time="${TIME_SAE_BASE:-03:00:00}" --job-name=fid-saebase32 \
    --export=ALL,STAGE=sae_base,BATCH=16,SUBMIN=32)"
  j_fds=$(sbatch --parsable --partition=cpu --cpus-per-task=2 --mem=56G --time=00:30:00 --job-name=fid-sets-fd \
    --export=ALL,STAGE=sets,BUILD_SETS=fd_docs $S)
  echo "fd_docs set: $j_fds -> fd: $(sb --time="${TIME_FD:-01:30:00}" --job-name=fid-fd --dependency=afterok:$j_fds \
    --export=ALL,STAGE=fd,BATCH=64)"
  # decode reads main/calib.pt (written by whichever fidelity job starts first): wait for the wikitext job
  j_dec=$(sb --time="${TIME_DECODE:-12:00:00}" --job-name=fid-decode --dependency=afterok:"${ids[1]}" \
    --export=ALL,STAGE=decode)
  echo "decode: $j_dec"
  exit 0
fi
# 12-04 follow-ups (plan: figures + sampler / FD-per-block / noise chains). followup_check: 16-doc versions to size
# the real jobs (OUT_ROOT=.../check); followup: the real jobs. One arm per job (AICR rule 2).
if [[ "$what" == "followup_check" || "$what" == "followup" ]]; then
  sb() { sbatch --parsable --partition=rtx-batch --gres=gpu:1 --cpus-per-task=4 --mem=${MEM:-48G} "$@" $S; }
  if [[ "$what" == "followup_check" ]]; then
    export OUT_ROOT="${OUT_ROOT:-/scratch/$USER/specdec_af_llama/outputs/eval/fidelity_1202/check}"
    echo "fd_blocks_B: $(sb --time=00:45:00 --job-name=fidc-fdB --export=ALL,STAGE=fd_blocks,PART=B,BATCH=64,MAX_SEQS=512)"
    echo "sampler sde: $(sb --time=00:45:00 --job-name=fidc-sde --export=ALL,STAGE=sampler,SAMPLER=sde,MAX_SEQS=16,BATCH=16,DUMP=64)"
    echo "sampler cfg: $(sb --time=00:45:00 --job-name=fidc-cfg --export=ALL,STAGE=sampler,CFGW=2.0,MAX_SEQS=16,BATCH=16)"
    echo "noise write: $(sb --time=00:45:00 --job-name=fidc-ncw --export=ALL,STAGE=noise_chains,NC=write,SET=owt_glp,MAX_SEQS=16,BATCH=16)"
    exit 0
  fi
  echo "position (cpu): $(sbatch --parsable --partition=cpu --cpus-per-task=1 --mem=8G --time=00:45:00 \
    --job-name=fid-position --export=ALL,STAGE=position $S)"
  for part in B P; do
    echo "fd_blocks_$part: $(sb --time="${TIME_FDB:-06:00:00}" --job-name=fid-fd$part --export=ALL,STAGE=fd_blocks,PART=$part,BATCH=64)"
  done
  # steps sweep (ode, w=1) + guidance sweep (ode, 50 steps) + ODE vs SDE x 3 seeds (+ SDE at 100 / 200 steps)
  for st in 5 10 20 100; do
    echo "sampler ode s$st: $(sb --time="${TIME_SMP:-01:30:00}" --job-name=fid-smp-s$st --export=ALL,STAGE=sampler,STEPS=$st,BATCH=16)"
  done
  for w in 1.5 2.0 3.0; do
    echo "sampler ode w$w: $(sb --time="${TIME_SMP:-01:30:00}" --job-name=fid-smp-w$w --export=ALL,STAGE=sampler,CFGW=$w,BATCH=16)"
  done
  for smp in ode sde; do
    for seed in 0 1 2; do
      echo "sampler $smp seed$seed: $(sb --time="${TIME_SMP:-01:30:00}" --job-name=fid-smp-$smp$seed \
        --export=ALL,STAGE=sampler,SAMPLER=$smp,DITSEED=$seed,DUMP=4096,BATCH=16)"
    done
  done
  for st in 100 200; do
    echo "sampler sde s$st: $(sb --time="${TIME_SMP_LONG:-03:00:00}" --job-name=fid-smp-sde-s$st \
      --export=ALL,STAGE=sampler,SAMPLER=sde,STEPS=$st,DUMP=4096,BATCH=16)"
  done
  for set in owt_glp wikitext; do
    for nc in write mlp; do
      bs=16; [[ "$set" == "wikitext" ]] && bs=8
      echo "noise_chains $nc $set: $(sb --time="${TIME_NC:-03:00:00}" --job-name=fid-nc-$nc-$set \
        --export=ALL,STAGE=noise_chains,NC=$nc,SET=$set,BATCH=$bs)"
    done
  done
  exit 0
fi
echo "unknown: $what" >&2; exit 2
