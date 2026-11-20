#!/bin/bash
# Submit the tokenization array, then the merge after it (afterok). Run from the repo root on the login node.
#   bash scripts/aicr/tokenize_submit.sh            # submit
#   N_TASKS=16 bash scripts/aicr/tokenize_submit.sh  # fewer, larger tasks (array range adjusts)
# Before the first real run, list the resolved source files on a login node (light, no tokenization):
#   python scripts/aicr/tokenize_shard.py --source fineweb_edu --list; python scripts/aicr/tokenize_shard.py --source owt --list
set -euo pipefail
N_TASKS="${N_TASKS:-32}"
N_SOURCES=2
mkdir -p "/scratch/$USER/logs"
LAST=$((N_SOURCES * N_TASKS - 1))
A=$(sbatch --parsable --array="0-${LAST}%4" --export=ALL,N_TASKS="$N_TASKS" scripts/aicr/tokenize_array.sbatch)
M=$(sbatch --parsable --dependency="afterok:${A}" scripts/aicr/tokenize_merge.sbatch)
echo "array=$A merge=$M"
