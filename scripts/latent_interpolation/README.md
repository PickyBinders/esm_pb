# ESMFold2 latent-space interpolation

Reproduces, for ESMFold2, the AF3 experiment that probes how *smooth* the
model's latent space is: interpolate the trunk representations between two
sequences and re-run only the diffusion head, then measure how the output
structure changes across the interpolation.

## Background: the AF3 version

The AF3 experiment:

1. Run AF3 with `--save_embeddings=true` → dump the trunk `single_embeddings` and
   `pair_embeddings`.
2. Element-wise interpolate those embeddings over 21 steps (`single` / `pair` /
   `both`), padded to a common token bucket.
3. Re-run AF3 with `--run_data_pipeline=false --import_embeddings=<npz>` so only
   the diffusion head runs on the interpolated latents. The atom scaffold is
   pinned to one endpoint (every output is `1jzd_model.cif`).
4. Score each step's structure against a reference (OpenStructure).

## ESMFold2 mapping

ESMFold2 is a local PyTorch model, so no container hacking is needed — we split
the forward pass in Python.

| AF3                          | ESMFold2                                             |
| ---------------------------- | --------------------------------------------------- |
| Pairformer → (single, pair)  | "parcae" trunk → **pair only** `z`                  |
| `pair_embeddings` (post-trunk) | `z` / `z_trunk` `[1,L,L,256]` — the true analogue |
| `single_embeddings` (post-trunk) | *none*; `s_trunk` is always `None`              |
| single fed to diffusion      | `x_inputs` / `s_inputs` `[1,L,451]` (pre-trunk embed) |

**Important:** ESMFold2's trunk is pair-only. All the ESMC-LM + trunk information
lives in the pair `z`; the "single" (`x_inputs`) is a shallow pre-trunk
sequence/reference-conformer embedding. So `pair` and `both` are the faithful
smoothness tests; the `single` mode is included for parity but is expected to
behave differently from AF3's single test.

## Method

- The atom/token **scaffold is fixed** to the scaffold sequence (default `1jzd`,
  134 aa), matching AF3's `1jzd_model` outputs. The source sequence (default the
  131-aa `1ezf` domain) latent is zero-padded to the scaffold length.
- Latents are linearly interpolated over `--steps` steps; `alpha=0` = source-latent
  end, `alpha=1` = native scaffold prediction.
- Only `structure_head.sample(...)` + `confidence_head(...)` are re-run per step.
  A fixed `--seed` keeps diffusion noise constant so the trajectory reflects the
  latent, not sampling noise.
- Because the scaffold is fixed, all step structures share residue ordering, so
  scoring uses index-based TM-score / RMSD (no alignment needed).

## Usage

```bash
# On a GPU node (edit the env-activation TODO in run_interpolation.sh first):
sbatch scripts/latent_interpolation/run_interpolation.sh

# Or directly:
python scripts/latent_interpolation/interpolate_esmfold2.py \
    --model_id biohub/ESMFold2 --steps 21 --seed 0 \
    --modes single pair both --save_latents
python scripts/latent_interpolation/score_interpolation.py
```

Key flags: `--source_seq/--scaffold_seq` (or `--source_name/--scaffold_name`),
`--model_id` (or a local checkpoint path), `--num_sampling_steps`, `--out_root`.

## Outputs (under `--out_root`, default in the benchmarking workspace)

```
output/
  embeddings/{source,scaffold}.pt          # captured trunk latents (with --save_latents)
  interpolation_{single,pair,both}/
    structures/step_{i}.pdb                 # per-step predicted structure
    confidence/step_{i}.json                # pLDDT / pTM / ipTM / complex pLDDT
    scores.csv                              # TM/RMSD smoothness (after scoring)
  scores_summary.json
```
