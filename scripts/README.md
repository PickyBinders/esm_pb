# scripts

Standalone scripts for running ESMFold2 and its experimental variations.

Unlike the `esm` package (importable library code) and `cookbook/` (tutorials),
this folder holds runnable experiment drivers + SLURM launchers. Scripts add the
Biohub `transformers` fork and this repo to `sys.path` at import time, so they run
without an editable install. Large outputs are written to a workspace directory
outside the repo (see each script's `--out_root` default) so they are not tracked.

## Contents

- `run_esmfold2/` — Default ESMFold2 runner: build MSAs (`msa`), fold FASTAs
  (`model`, MSA-conditioned when available, array-shardable), and score template
  structures (`score`). SLURM launchers for the MSA and fold stages included.
- `latent_interpolation/` — Interpolate ESMFold2 trunk latents (single / pair /
  both) between two sequences and re-run only the diffusion + confidence heads, to
  probe how smooth the latent space is. Analogue of the AF3 CHEAP interpolation
  experiment.
- `score_mode/` — Run ESMFold2 score-only mode: evaluate the confidence head on a
  fixed template structure (no diffusion) to rescore predicted models / decoys.
  `minimal` (embedder + confidence, no ESMC) or `trunk` (also run the pair trunk).
