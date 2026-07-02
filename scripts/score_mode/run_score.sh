#!/bin/bash
#SBATCH --job-name=esmfold2_score
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --partition=schwede-a100,a100,l40s,a100-80g
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --qos=a100-30min,schwede,l40s-30min
#SBATCH --chdir=/scicore/home/schwede/follon0000/esmfold2_dev/esm_pb/scripts/score_mode
#SBATCH --output=logs/slurm/score/%A.out
#SBATCH --export=ALL

set -euo pipefail

# Score a SINGLE complex: one template PDB + one FASTA (one record per chain).
# The scored sequence is ALWAYS taken from the FASTA (never read from the PDB).
#
# Submit (pick one — positional args are most reliable on SLURM):
#   sbatch run_score.sh /path/to/model.pdb /path/to/target.fasta
#   sbatch run_score.sh /path/to/model.pdb /path/to/target.fasta trunk /path/to/out
#   TEMPLATE=... FASTA=... MODE=minimal OUT=... sbatch --export=ALL run_score.sh
#
# Default MODE: minimal.  Default OUT: <template>_scores.

# Positional args override env (sbatch always forwards script args to the job).
TEMPLATE="${1:-${TEMPLATE:-}}"
FASTA="${2:-${FASTA:-}}"
MODE="${3:-${MODE:-minimal}}"
OUT="${4:-${OUT:-}}"

if [[ -z "$TEMPLATE" || ! -f "$TEMPLATE" ]]; then
  echo "TEMPLATE is required and must be a file (got: '${TEMPLATE}')" >&2
  echo "Usage: sbatch $(basename "${BASH_SOURCE[0]}") TEMPLATE.pdb FASTA [MODE] [OUT]" >&2
  exit 1
fi
if [[ -z "$FASTA" || ! -f "$FASTA" ]]; then
  echo "FASTA is required and must be a file (got: '${FASTA}')" >&2
  echo "Usage: sbatch $(basename "${BASH_SOURCE[0]}") TEMPLATE.pdb FASTA [MODE] [OUT]" >&2
  exit 1
fi
OUT="${OUT:-${TEMPLATE%.*}_scores}"

source ~/mambaforge/etc/profile.d/conda.sh
conda activate esmfold2_dev
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export ESMCFOLD_CCD_PATH=/scicore/home/schwede/follon0000/esmfold2_benchmarking/models/ccd.pkl

mkdir -p logs/slurm/score "$OUT"

echo "MODE=$MODE TEMPLATE=$TEMPLATE FASTA=$FASTA OUT=$OUT" >&2

python ../run_esmfold2/run_esmfold2.py score \
  "$TEMPLATE" \
  --fasta "$FASTA" \
  --mode "$MODE" \
  --num_loops 3 \
  --output_dir "$OUT" \
  --skip_existing
