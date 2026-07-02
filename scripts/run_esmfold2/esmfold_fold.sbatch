#!/bin/bash
#SBATCH --job-name=esmfold_fold
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=32G
#SBATCH --time=6:00:00
#SBATCH --partition=schwede-h200,a100-80g,h200,l40s
#SBATCH --qos=schwede,h200-6hours,a100-6hours,l40s-6hours
#SBATCH --array=0-0
#SBATCH --output=logs/slurm/fold/%x_%A_%a.out

# Stage 2 (GPU): fold a FASTA folder, model loaded once per shard. One array task per shard.
# Set --array=0-(N-1) and SHARDS=N to match. Auto-uses <INPUT>_msas if it exists (MSA-conditioned).
#   sbatch --array=0-3 --export=ALL,INPUT=fastas/,SHARDS=4 run_esmfold2/esmfold_fold.sbatch
# Pass extra fold flags directly via FOLD_ARGS:
#   sbatch --array=0-3 --export=ALL,INPUT=fastas/,SHARDS=4,FOLD_ARGS="--num_seeds 3 --no_msa" run_esmfold2/esmfold_fold.sbatch
# Optional fallback if your SLURM ever strips leading '--' from exported values:
#   echo '--no_msa --num_seeds 3' > /tmp/args.txt
#   sbatch --array=0-3 --export=ALL,INPUT=fastas/,SHARDS=4,FOLD_ARGS_FILE=/tmp/args.txt run_esmfold2/esmfold_fold.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

# SLURM runs a COPY of this script from /var/spool, so $BASH_SOURCE is useless here.
# Point at run_esmfold2.py by absolute path (override with RUN_ESMFOLD=... if you moved it).
RUN_ESMFOLD2="${RUN_ESMFOLD2:-/scicore/home/schwede/follon0000/esmfold2_dev/esm_pb/scripts/run_esmfold2/run_esmfold2.py}"
test -f "$RUN_ESMFOLD2" || { echo "run_esmfold2.py missing: $RUN_ESMFOLD2 (set RUN_ESMFOLD2=...)"; exit 1; }

export HF_HOME=/scicore/home/schwede/follon0000/.cache/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
export TRANSFORMERS_OFFLINE=True
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CCD=/scicore/home/schwede/follon0000/esmfold2_benchmarking/models/ccd.pkl
if [[ ! -f "$CCD" ]]; then
  mkdir -p "$(dirname "$CCD")"
  cp -L /scicore/home/schwede/durair0000/.cache/huggingface/hub/models--biohub--ESMFold2/snapshots/1ebf0e3481a5184eb6171d40615c79e384b48796/ccd.pkl "$CCD"
fi
test -f "$CCD" || { echo "ccd.pkl missing: $CCD"; exit 1; }
export ESMCFOLD_CCD_PATH="$CCD"

PY=/scicore/home/schwede/follon0000/mambaforge/envs/esmfold2_dev/bin/python

_fold_args=()
if [[ -n "${FOLD_ARGS_FILE:-}" ]]; then
  if [[ ! -f "$FOLD_ARGS_FILE" ]]; then
    echo "ERROR: FOLD_ARGS_FILE not found: $FOLD_ARGS_FILE" >&2
    exit 1
  fi
  _line=$(tr -d '\r\n' < "$FOLD_ARGS_FILE")
  # shellcheck disable=SC2206
  _fold_args=($_line)
elif [[ -n "${FOLD_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  _fold_args=($FOLD_ARGS)
fi
echo "fold argv: ${_fold_args[*]:-}" >&2
$PY "$RUN_ESMFOLD2" model "${INPUT}" \
  --num_shards "${SHARDS:-4}" --shard_index "${SLURM_ARRAY_TASK_ID}" "${_fold_args[@]}"
