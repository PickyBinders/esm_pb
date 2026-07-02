#!/bin/bash
#SBATCH --job-name=esmfold_msa
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=12:00:00
#SBATCH --partition=bigmem
#SBATCH --qos=1day
#SBATCH --output=logs/slurm/msa/%x_%j.out

# Stage 1 (CPU): build shared a3m dir for all chains in a FASTA folder, one colabfold_search.
# The environmental-DB step needs ~400G+ RAM (hence bigmem + --mem=500G).
#   sbatch --export=ALL,INPUT=fastas/ sbatch/esmfold_msa.sbatch
# Faster / low-memory (UniRef only, runs on the normal 'scicore' partition with less RAM):
#   sbatch --export=ALL,INPUT=fastas/,MSA_ARGS="--use-env 0" scripts/esmfold_msa.sbatch
set -euo pipefail
export PATH=$HOME/mambaforge/bin:$PATH
source activate esmfold2
cd "${SLURM_SUBMIT_DIR:-.}"

# SLURM runs a COPY of this script from /var/spool, so $BASH_SOURCE is useless here.
# Point at run_esmfold2.py by absolute path (override with RUN_ESMFOLD=... if you moved it).
RUN_ESMFOLD2="${RUN_ESMFOLD2:-/scicore/home/schwede/follon0000/esmfold2_dev/esm_pb/scripts/run_esmfold2/run_esmfold2.py}"
test -f "$RUN_ESMFOLD2" || { echo "run_esmfold2.py missing: $RUN_ESMFOLD2 (set RUN_ESMFOLD2=...)"; exit 1; }

python "$RUN_ESMFOLD2" msa "${INPUT}" --threads "${SLURM_CPUS_PER_TASK}" --colabfold --use-env 0 #${MSA_ARGS:-} #
