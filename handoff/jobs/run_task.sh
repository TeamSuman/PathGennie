#!/bin/bash
# Run line number $TASK_ID (1-based) of a task file: one shell command per line.
#   run_task.sh TASKFILE [TASK_ID]
# TASK_ID defaults to SLURM_ARRAY_TASK_ID or PBS_ARRAY_INDEX. Each task gets one
# core's worth of threads unless the command sets its own worker count.
set -euo pipefail
TASKFILE=$1
TASK_ID=${2:-${SLURM_ARRAY_TASK_ID:-${PBS_ARRAY_INDEX:-}}}
[ -n "$TASK_ID" ] || { echo "no task id"; exit 2; }
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CMD=$(sed -n "${TASK_ID}p" "$TASKFILE")
[ -n "$CMD" ] || { echo "task $TASK_ID: empty line in $TASKFILE"; exit 3; }
echo "[$(date -Is)] task $TASK_ID on $(hostname): $CMD"
START=$(date +%s)
bash -c "$CMD"
echo "[$(date -Is)] task $TASK_ID done in $(( $(date +%s) - START )) s"
