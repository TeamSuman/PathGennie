#!/bin/bash
# Array job over a task file (one command per line). Submit with, e.g.:
#   N=$(wc -l < tasks.txt); sbatch --array=1-$N%50 handoff/jobs/slurm_array.sbatch tasks.txt
# Set --cpus-per-task to the worker count the commands use (1 for single-process tasks).
#SBATCH --job-name=pg-committor
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1           # EDIT to match --workers in the commands
#SBATCH --mem-per-cpu=2G
#SBATCH --time=12:00:00             # EDIT
#SBATCH --output=logs/%x-%A_%a.out
###SBATCH --partition=cpu           # EDIT
###SBATCH --account=YOUR_ACCOUNT    # EDIT
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs
# module purge; module load anaconda3          # EDIT
eval "$(conda shell.bash hook)"; conda activate "${ENV_NAME:-pathgennie-committor}"
export OMP_NUM_THREADS=1
bash handoff/jobs/run_task.sh "$1"
