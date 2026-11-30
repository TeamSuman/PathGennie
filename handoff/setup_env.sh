#!/bin/bash
# Create the conda environment for the committor work and check it.
#   bash handoff/setup_env.sh            # create env "pathgennie-committor" and test
#   ENV_NAME=myenv bash handoff/setup_env.sh
# Adapt the module/conda lines for your cluster. CPU-only PyTorch is enough: vacuum
# alanine dipeptide runs on CPU cores; GPUs are not used in this phase.
set -euo pipefail
ENV_NAME=${ENV_NAME:-pathgennie-committor}
cd "$(dirname "$0")/.."

# module purge; module load anaconda3        # EDIT for your cluster
command -v conda >/dev/null || { echo "conda/mamba not found: load it first"; exit 1; }
eval "$(conda shell.bash hook)"
SOLVER=conda; command -v mamba >/dev/null && SOLVER=mamba

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  $SOLVER create -y -n "$ENV_NAME" -c conda-forge python=3.11 numpy scipy h5py pyyaml tqdm \
      mdanalysis "pydantic>=2" openmm pytest pip
fi
conda activate "$ENV_NAME"
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e .

export OMP_NUM_THREADS=1
python - <<'PY'
import openmm, torch, scipy, h5py, pathgennie
print("openmm", openmm.__version__, "| torch", torch.__version__, "| scipy", scipy.__version__,
      "| pathgennie", pathgennie.__version__)
print("platforms:", [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())])
PY
python -m pytest -q -m "not slow"
echo "Environment $ENV_NAME ready."
