#!/usr/bin/env bash
# Mirror what cannot be regenerated from /scratch (30-day purge) to the project volume, with sha256 verification.
# Copies per run dir: milestones/, checkpoints/final.pt, manifest.json, chunk_norm_stats.pt / latent_interface*.pt /
# *_summary.json / training_summary.json / training_log.csv / inflight.jsonl / wandb_url.txt, resolved configs,
# and exported latents (latents/). Resume checkpoints (with optimizer) are NOT mirrored.
#
#   bash scripts/aicr/mirror_to_work.sh <run_dir> [<run_dir> ...]
#   SRC_ROOT=/scratch/$USER/specdec_af_llama  DEST_ROOT=/work/neu/p2026_0038_neu/$USER/llama1b
#   MIN_FREE_GB=70   DRY_RUN=1 (rsync --dry-run, no verification)
#
# A pre-check requires >= MIN_FREE_GB free on DEST_ROOT's filesystem (the volume is shared and nearly full: ask
# before the first big sync). Layout under DEST_ROOT mirrors the path of each run dir below SRC_ROOT.
# Exit status != 0 on low space, rsync failure, or any sha256 mismatch.
set -euo pipefail

SRC_ROOT="${SRC_ROOT:-/scratch/$USER/specdec_af_llama}"
DEST_ROOT="${DEST_ROOT:-/work/neu/p2026_0038_neu/$USER/llama1b}"
MIN_FREE_GB="${MIN_FREE_GB:-70}"
DRY_RUN="${DRY_RUN:-0}"

[[ $# -ge 1 ]] || { echo "usage: $0 <run_dir> [<run_dir> ...]  (paths under $SRC_ROOT)" >&2; exit 2; }

mkdir -p "$DEST_ROOT"
free_kb=$(df -Pk "$DEST_ROOT" | awk 'NR==2 {print $4}')
free_gb=$(( free_kb / 1024 / 1024 ))
if (( free_gb < MIN_FREE_GB )); then
  echo "ERROR: only ${free_gb} GB free on $(df -P "$DEST_ROOT" | awk 'NR==2 {print $1}') (need >= ${MIN_FREE_GB} GB). Not syncing." >&2
  exit 3
fi
echo "free space on DEST_ROOT: ${free_gb} GB (>= ${MIN_FREE_GB})"

RSYNC_OPTS=(-a --partial --human-readable --info=progress2)
[[ "$DRY_RUN" == 1 ]] && RSYNC_OPTS+=(--dry-run)

rc=0
for run in "$@"; do
  run="${run%/}"
  [[ -d "$run" ]] || { echo "skip (not a dir): $run" >&2; rc=1; continue; }
  rel="${run#"$SRC_ROOT"/}"
  dest="$DEST_ROOT/$rel"
  mkdir -p "$dest"
  echo "== $run -> $dest"
  rsync "${RSYNC_OPTS[@]}" \
    --include='milestones/***' \
    --include='checkpoints/' --include='checkpoints/final.pt' \
    --include='manifest.json' --include='chunk_norm_stats.pt' --include='chunk_norm_summary.json' \
    --include='latent_interface*.pt' --include='*_summary.json' --include='training_summary.json' \
    --include='training_log.csv' --include='train.csv' --include='inflight.jsonl' --include='wandb_url.txt' \
    --include='*.yaml' --include='resolved_config*.json' --include='latents/***' \
    --exclude='*' \
    "$run"/ "$dest"/ || { echo "ERROR: rsync failed for $run" >&2; rc=1; continue; }

  [[ "$DRY_RUN" == 1 ]] && continue
  # sha256 verification of every mirrored file against the source (cmp-by-hash, not by size/mtime).
  bad=0
  while IFS= read -r f; do
    a=$(sha256sum "$run/$f" | cut -d' ' -f1)
    b=$(sha256sum "$dest/$f" | cut -d' ' -f1)
    if [[ "$a" != "$b" ]]; then echo "SHA256 MISMATCH: $f" >&2; bad=1; fi
  done < <(cd "$dest" && find . -type f ! -name '*.tmp' | sed 's|^\./||' | sort)
  if (( bad )); then rc=1; else echo "sha256 OK: $dest"; fi
done
exit $rc
