# score_mode

Run ESMFold2 in **score-only mode**: evaluate the confidence head on an existing
(fixed) structure instead of predicting a new one. This is the ESMFold2 analogue
of AF3Score-style decoy rescoring — useful for ranking predicted models, docking
poses, or Rosetta decoys without paying for diffusion.

## What it does

`ESMFold2Model.score(...)` takes a template structure as `template_atom_coords`
and runs the confidence head on it. Diffusion is **skipped**. Two modes:

| mode      | `use_trunk_z` | pipeline                              | ESMC needed |
| --------- | ------------- | ------------------------------------- | ----------- |
| `minimal` | `False`       | inputs embedder → confidence          | no          |
| `trunk`   | `True`        | inputs embedder → pair trunk → conf.  | yes         |

In `minimal` mode the pair state `z` is zero and the trunk (ESMC-LM + recycling)
is skipped entirely, so it is fast and needs no language-model weights.

By default only backbone atoms **N/CA/C/O** are read from the template
(matching the AF3Score decoy benchmark); unresolved sidechains are masked and CA
becomes the distogram representative so pTM does not collapse. Pass `--all_atoms`
(to `run_esmfold2.py score`) to map every template atom.

The scored sequence is **always** taken from a FASTA (one record per chain) and
is never read from the template.

## Files

Both launchers wrap `../run_esmfold2/run_esmfold2.py score`, which requires
`--fasta` and never reads the sequence from the PDB.

- `run_score.sh` — SLURM launcher (GPU) for a **single complex**: one template
  PDB + one FASTA. Args (positional or env): `TEMPLATE.pdb FASTA [MODE] [OUT]`.
- `run_score_array.sh` — SLURM **array** launcher over the full Rosetta-decoy
  dataset (one task per target, ~134 targets); a near-copy of the benchmark
  `run_decoy_score_array_bb.sh`. Args (positional or env): `[MODE] [OUT]`.

## Usage

```bash
# Single complex (minimal mode)
sbatch run_score.sh /path/to/model.pdb /path/to/target.fasta

# Single complex with the pair trunk (needs ESMC) + custom output dir
sbatch run_score.sh /path/to/model.pdb /path/to/target.fasta trunk /path/to/out

# Full decoy dataset (array), trunk mode
sbatch run_score_array.sh trunk

# Full decoy dataset, minimal mode, custom results root
sbatch run_score_array.sh minimal /path/to/out_root
```

## Output

Written by `run_esmfold2.py score` into `--output_dir` (default: `<input>_scores`):

- `<name>.score.json` per PDB — `mean_plddt`, `ptm`, `iptm`, `mean_pae`, plus run
  settings (`mode`, `backbone_only`, template path). Per-residue `plddt` is
  included with `--save_plddt`.
- `esmfold2_scores.csv` — one row per scored structure (sharded runs write
  `esmfold2_scores.shard<i>.csv`).
- `<name>_pae.json` — full pAE matrix, only with `--save_pae`.

For the array script, outputs land under `${OUT}/<target>/` (default
`esmfold2_benchmarking/results/esmfold2_decoy_scores_<mode>/<target>/`).
