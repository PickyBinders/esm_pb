#!/bin/bash
#SBATCH --job-name=esm2-decoy-score
#SBATCH --array=0-133
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --partition=a100-80g,schwede-h200,l40s,a100,h200
#SBATCH --qos=a100-30min,h200-30min,l40s-30min
#SBATCH --time=00:30:00
#SBATCH --chdir=/scicore/home/schwede/follon0000/esmfold2_benchmarking/decoys
#SBATCH --output=logs/decoy_score_%A_%a.out
#SBATCH --export=ALL

# Score Rosetta decoys: one SLURM array task per target (~134 targets).
# The scored sequence is ALWAYS taken from the per-target FASTA (never the PDB).
#
# Outputs: ${OUT}/<target>/esmfold2_scores.csv  (OUT is the results root, not per-target)
#
# Submit (pick one — positional args are most reliable on SLURM):
#   sbatch run_score_array.sh trunk
#   sbatch run_score_array.sh trunk /path/to/esmfold2_decoy_scores_trunk_v2
#   MODE=minimal OUT=/path/to/root sbatch --export=ALL run_score_array.sh
#
# Default OUT: results/esmfold2_decoy_scores_${MODE} under esmfold2_benchmarking/

set -euo pipefail

RESULTS_ROOT=/scicore/home/schwede/follon0000/esmfold2_benchmarking/results

# Positional args override env (sbatch always forwards script args to the job).
_mode="${MODE:-trunk}"
_out="${OUT:-}"
if [[ $# -ge 1 && -n "${1:-}" ]]; then _mode="$1"; fi
if [[ $# -ge 2 && -n "${2:-}" ]]; then _out="$2"; fi
MODE="$_mode"
OUT="${_out:-${RESULTS_ROOT}/esmfold2_decoy_scores_${MODE}}"

# Resolve relative OUT against benchmark root (run dir is decoys/).
if [[ "$OUT" != /* ]]; then
  OUT="/scicore/home/schwede/follon0000/esmfold2_benchmarking/${OUT#./}"
fi

source ~/mambaforge/etc/profile.d/conda.sh
conda activate esmfold2_dev
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export ESMCFOLD_CCD_PATH=/scicore/home/schwede/follon0000/esmfold2_benchmarking/models/ccd.pkl

DECOYS=/scicore/home/schwede/skrinj0000/af3_test/community_paper/cheap/decoys
FASTA_DIR=/scicore/home/schwede/follon0000/esmfold2_benchmarking/decoys/fastas

mkdir -p logs "$OUT"

mapfile -t TARGETS < <(ls -1 "$DECOYS" | grep -v '^natives$' | sort)
TARGET=${TARGETS[$SLURM_ARRAY_TASK_ID]}
OUTPUT_DIR="$OUT/$TARGET"

echo "MODE=$MODE OUT_ROOT=$OUT TARGET=$TARGET OUTPUT_DIR=$OUTPUT_DIR" >&2

python /scicore/home/schwede/follon0000/esmfold2_dev/esm_pb/scripts/run_esmfold2/run_esmfold2.py score \
  "$DECOYS/$TARGET" \
  --fasta "$FASTA_DIR/$TARGET.fasta" \
  --mode "$MODE" \
  --num_loops 3 \
  --output_dir "$OUTPUT_DIR" \
  --skip_existing \
  --all_atoms #optional
