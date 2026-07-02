# run_esmfold2

The default ESMFold2 runner: fold FASTAs (optionally MSA-conditioned) and/or
score template structures. This is the general-purpose driver behind the other
`scripts/` experiments.

## Files

- `run_esmfold2.py` — single entry point with three subcommands:
  - `msa`   — CPU: build a shared a3m dir for all chains with one `colabfold_search`.
  - `model` — GPU: fold every FASTA (each FASTA = one complex, one chain per record),
    loading the model once per shard. Auto-uses `<input>_msas` (→ `biohub/ESMFold2`)
    when present, else single-sequence `biohub/ESMFold2-Fast`.
  - `score` — GPU: score template PDB(s) with the confidence head only (no diffusion),
    `--mode minimal` (embedder + confidence) or `--mode trunk` (also run the pair trunk).
- `esmfold_msa.sbatch` — Stage 1 launcher (CPU, `bigmem`).
- `esmfold_fold.sbatch` — Stage 2 launcher (GPU, array-shardable).

SLURM runs a copy of the batch script from `/var/spool`, so the launchers cannot
locate themselves via `$BASH_SOURCE`. They instead point at `run_esmfold2.py` by
absolute path; override with `RUN_ESMFOLD2=/path/to/run_esmfold2.py` if you move it.

## Usage

```bash
# 1. MSAs (CPU)
sbatch --export=ALL,INPUT=fastas/ esmfold_msa.sbatch
#   or directly:  python run_esmfold2.py msa fastas/

# 2. Fold (GPU); shard across an array
sbatch --array=0-3 --export=ALL,INPUT=fastas/,SHARDS=4 esmfold_fold.sbatch
#   or directly:  python run_esmfold2.py model fastas/

# 3. Score decoys against a target sequence (GPU)
python run_esmfold2.py score decoys/1abc/ --fasta targets/1abc.fasta --mode minimal
```

Extra fold flags go directly on the command line via `FOLD_ARGS`, e.g.
`sbatch --array=0-3 --export=ALL,INPUT=fastas/,SHARDS=4,FOLD_ARGS="--num_seeds 20 --no_msa" esmfold_fold.sbatch`.
`FOLD_ARGS_FILE=/path/to/args.txt` is an optional fallback if your site's SLURM
ever strips leading `--` from exported values.

## Environment notes (from the original benchmarking setup)

- Runs in the `esmfold2` conda/mamba env; the fold launcher uses a hardcoded
  interpreter path (`mambaforge/envs/esmfold2/bin/python`) and offline HF cache.
- `ESMCFOLD_CCD_PATH` must point at a `ccd.pkl`; the fold launcher copies one from
  the shared HF snapshot on first run.
- These paths are specific to the original scicore workspace — adjust the env
  activation, interpreter, and cache paths for your setup.

## Relationship to the other script folders

`score_mode/` and `latent_interpolation/` are focused, self-contained experiment
drivers. `run_esmfold2.py` is the broader production pipeline and expects the
packages to be importable from an activated env. The `score_mode/` launchers
(`run_score.sh`, `run_score_array.sh`) call this script's `score` subcommand,
which wraps the `ESMFold2Model.score(...)` API.
