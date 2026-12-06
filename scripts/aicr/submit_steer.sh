#!/bin/bash
# Submit the steering stages (plan / notebook: steering_plan_1204.md). Run on the AICR login node from ~/SDAF after
# syncing the repo and the AxBench-mini data dir (laptop: outputs/steer/axbench_mini -> $SDAF_ROOT/steer/axbench_mini).
# Defaults (12-05): DiT-L final.pt, 20 SDE steps (steer.sbatch).
#
#   bash scripts/aicr/submit_steer.sh smoke3        # DiT-L: timings, magnitudes, projection diagnostic
#   bash scripts/aicr/submit_steer.sh g1            # DiT-L chat-format fidelity (chat_alpaca set from the 12-04 clean run)
#   bash scripts/aicr/submit_steer.sh g3 GRID_FILE [T_S] [TIME]   # G3: 4 concept quarters x 5 method groups = 20 jobs
#   bash scripts/aicr/submit_steer.sh gen TAG "METHODS" [CONCEPTS] [TIME]
#
# Sizing: 1 GPU, 4 CPU, 48G (steer.sbatch); --time from the smoke3 timings (TIME_* / arguments override).
set -euo pipefail
cd "${SDAF_REPO:-$HOME/SDAF}"
S=scripts/aicr/steer.sbatch
what="${1:?smoke|smoke3|g1|g3|gen}"
sb() { sbatch --parsable --partition=rtx-batch --gres=gpu:1 --cpus-per-task=4 --mem=${MEM:-48G} "$@" $S; }

case "$what" in
  smoke)  echo "smoke: $(sb --time="${TIME_SMOKE:-01:00:00}" --job-name=steer-smoke --export=ALL,STAGE=smoke)" ;;
  smoke3) echo "smoke3: $(sb --time="${TIME_SMOKE3:-03:00:00}" --job-name=steer-smoke3 --export=ALL,STAGE=smoke3)" ;;
  g1)     echo "g1: $(sb --time="${TIME_G1:-02:00:00}" --job-name=steer-g1L --export=ALL,STAGE=g1)" ;;
  g3)
    GF="${2:?GRID_FILE (repo-relative json)}"; TS="${3:-1.0}"; T="${4:-08:00:00}"
    groups=("A:clean prompt diffmean@B7 diffmean@F"
            "B:projc_x@B7 projc_null@B7"
            "C:rcontrast_instr@B7 rcontrast_exemplar@B7"
            "D:contrast_instr@F contrast_exemplar@F"
            "E:rtangent_instr@B7 tangent_instr@F")
    for q in 0 5 10 15; do
      for g in "${groups[@]}"; do
        name="${g%%:*}"; methods="${g#*:}"
        echo "g3 $name c$q-$((q + 5)): $(sb --time="$T" --job-name="steer-g3$name$q" \
          --export=ALL,STAGE=gen,TAG="g3/$name/c$q",METHODS="$methods",CONCEPTS="$q $((q + 5))",GRID_FILE="$GF",T_S="$TS")"
      done
    done
    ;;
  gen)
    TAG="${2:?TAG}"; METHODS="${3:?METHODS}"; CONCEPTS="${4:-0 20}"; T="${5:-12:00:00}"
    echo "gen $TAG: $(sb --time="$T" --job-name="steer-$TAG" \
      --export=ALL,STAGE=gen,TAG="$TAG",METHODS="$METHODS",CONCEPTS="$CONCEPTS")"
    ;;
  *) echo "unknown: $what" >&2; exit 2 ;;
esac
