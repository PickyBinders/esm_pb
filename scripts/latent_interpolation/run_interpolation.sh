#!/bin/bash
#SBATCH --job-name=esmfold2_interp
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --partition=schwede-a100,a100,l40s,a100-80g
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --qos=a100-30min,l40s-30min
#SBATCH --output=logs/slurm/latent/%A.out

set -euo pipefail

# Scripts live in the tracked esm_pb repo; outputs go to the benchmarking workspace.
# SLURM runs a COPY of this script from /var/spool, so $BASH_SOURCE is useless here.
# Point at the script dir by absolute path (override with HERE=... if you moved it).
HERE="${HERE:-/scicore/home/schwede/follon0000/esmfold2_dev/esm_pb/scripts/latent_interpolation}"
OUT_ROOT=/scicore/home/schwede/follon0000/esmfold2_benchmarking/latent_interpolation/output
mkdir -p "$(dirname "$OUT_ROOT")/logs" "$OUT_ROOT"

# --- Activate the environment used to run ESMFold2 (same scheme as the -------
# esmfold2_benchmarking scripts: conda activate + conda lib first on
# LD_LIBRARY_PATH, which fixes the scipy/_highs CXXABI_1.3.15 error). ---------
source ~/mambaforge/etc/profile.d/conda.sh
conda activate esmfold2_dev
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ESMCFOLD_CCD_PATH=/scicore/home/schwede/follon0000/esmfold2_benchmarking/models/ccd.pkl
# ---------------------------------------------------------------------------

python "$HERE/interpolate_esmfold2.py" \
    --model_id "${ESMFOLD2_MODEL_ID:-biohub/ESMFold2}" \
    --out_root "$OUT_ROOT" \
    --steps 21 \
    --seed 0 \
    --modes single pair both \
    --save_latents

python "$HERE/score_interpolation.py" --out_root "$OUT_ROOT"
