#!/bin/bash
# Start the learning-rate decay of a running / queued lr_schedule=wsd run NOW: the trainer polls <run_dir>/DECAY_NOW (every
# sync_every steps), ramps the LR linearly to lr_min_ratio over max(wsd_min_decay_steps, wsd_decay_frac x steps-so-far)
# (never past the nominal n_steps), and the run then ends on that decayed model with checkpoints/final.pt.
#   bash scripts/aicr/decay_now.sh <vae|dit> <run_name> [decay_steps]
set -euo pipefail
STAGE="${1:?vae|dit}"; RUN="${2:?run name}"; N="${3:-}"
DRY_RUN=1 source "${SDAF_REPO:-$HOME/SDAF}/scripts/aicr/aicr_env.sh" >/dev/null 2>&1 || true   # path variables only: safe on a login node
D="$(aicr_run_dir "$STAGE" "$RUN")"
[[ -d "$D" ]] || { echo "no such run dir: $D" >&2; exit 2; }
printf '%s\n' "$N" > "$D/DECAY_NOW"
echo "wrote $D/DECAY_NOW (decay length: ${N:-default}); the trainer picks it up within ~10 steps"
