#!/usr/bin/env python
"""ESMFold2 latent-space interpolation (analogue of the AF3 CHEAP experiment).

Pipeline (mirrors the AF3 hack that saved/imported trunk embeddings and re-ran
only the diffusion head):

  1. Run the ESMFold2 trunk for two sequences and capture the trunk latents:
       - single  = ``x_inputs`` / ``s_inputs``  [1, L, 451]  (pre-trunk input embed)
       - pair    = ``z`` / ``z_trunk``           [1, L, L, 256] (parcae trunk output)
  2. Linearly interpolate the latents over ``--steps`` steps (single / pair / both).
     The atom+token scaffold is held FIXED to one endpoint sequence (``--scaffold``),
     exactly like AF3 always emitting ``1jzd_model.cif``. The shorter sequence's
     latent is zero-padded to the scaffold length before interpolation.
  3. Re-run ONLY the diffusion structure head + confidence head on each interpolated
     latent, writing a PDB structure and a confidence JSON per step.

Architectural note: ESMFold2's trunk is pair-only (there is no post-trunk single;
``s_trunk`` is always ``None``). The pair latent ``z`` carries the ESMC-LM + trunk
information and is the faithful analogue of AF3's ``pair_embeddings``. The single
latent ``x_inputs`` is only a shallow sequence+reference-conformer embedding.

Endpoint convention: step 0 uses alpha=0 (source-sequence latent on the scaffold),
the last step uses alpha=1 (pure scaffold-sequence latent == native prediction).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# --- Make the local transformers / esm forks importable -------------------
# These scripts live inside esm_pb; the ESMFold2 model itself is in the
# Biohub transformers fork. Keep both on sys.path so the scripts run without
# an editable install.
_ESMFOLD2_DEV = "/scicore/home/schwede/follon0000/esmfold2_dev"
for _p in (
    os.path.join(_ESMFOLD2_DEV, "transformers_pb", "src"),
    os.path.join(_ESMFOLD2_DEV, "esm_pb"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

# Default output root (kept OUT of the tracked repo; large artifacts land here).
_DEFAULT_OUT = (
    "/scicore/home/schwede/follon0000/esmfold2_benchmarking/"
    "latent_interpolation/output"
)

# 131-aa 1ezf domain used in the AF3 interpolation (reference:A in the
# analysis/af3/1ezf/*/step_*.json alignments); a substring of the full 1EZF.
SEQ_1EZF_DOMAIN = (
    "NSLKTCYKYLNQTSRSFAAVIQALDGEMRNAVCIFYLVLRALDTLEDDMTISVEKKVPLLHNFHSFLYQPDW"
    "RFMESKEKDRQVLEDFPTISLEFRNLAEKYQTVIADICRRMGIGMAEFLDKHV"
)
# 1jzd chain C (input/sequences/1jzd.fasta), 134 aa.
SEQ_1JZD = (
    "GLFDAPGRSQFVPADQAFAFDFQQNQHDLNLTWQIKDGYYLYRKQIRITPEHAKIADVQLPQGVWHEDEFYG"
    "KSEIYRDRLTLPVTINQASAGATLTVTYQGAADAGFCYPPETKTVPLSEVVANNAAPQPV"
)


def load_model(model_id: str, device: str):
    from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model

    model = ESMFold2Model.from_pretrained(model_id).to(device).eval()
    return model


@torch.inference_mode()
def run_trunk(model, seq: str, device: str) -> dict:
    """Run featurisation + the pair trunk, returning latents and scaffold feats.

    Mirrors ``ESMFold2Model.forward`` up to (but not including) the diffusion head.
    """
    from transformers.models.esmfold2.protein_utils import prepare_protein_features

    raw = prepare_protein_features(seq)
    raw = {k: v.to(device) for k, v in raw.items()}

    tok_mask = raw["token_attention_mask"]
    atm_mask = raw["atom_attention_mask"]

    (
        res_type_oh,
        profile,
        deletion_mean,
        ref_element_oh,
        ref_atom_name_chars_oh,
        atom_to_token,
        atm_mask_p,
    ) = model._prepare_token_and_atom_features(
        raw["res_type"],
        tok_mask,
        atm_mask,
        raw["atom_to_token"],
        raw.get("msa"),
        raw.get("msa_attention_mask"),
        raw.get("deletion_mean"),
        raw["ref_element"],
        raw["ref_atom_name_chars"],
    )

    n_loops = model.config.num_loops
    (
        x_inputs,
        z,
        rel_pos,
        token_bonds_enc,
        pair_mask,
    ) = model._encode_inputs_and_trunk(
        res_type_oh=res_type_oh,
        profile=profile,
        deletion_mean=deletion_mean,
        ref_pos=raw["ref_pos"],
        atm_mask=atm_mask_p,
        ref_space_uid=raw["ref_space_uid"],
        ref_charge=raw["ref_charge"],
        ref_element_oh=ref_element_oh,
        ref_atom_name_chars_oh=ref_atom_name_chars_oh,
        atom_to_token=atom_to_token,
        token_index=raw["token_index"],
        residue_index=raw["residue_index"],
        asym_id=raw["asym_id"],
        sym_id=raw["sym_id"],
        entity_id=raw["entity_id"],
        mol_type=raw["mol_type"],
        token_bonds=raw["token_bonds"],
        tok_mask=tok_mask,
        input_ids=raw.get("input_ids"),
        lm_hidden_states=None,
        msa=raw.get("msa"),
        has_deletion=raw.get("has_deletion"),
        deletion_value=raw.get("deletion_value"),
        msa_attention_mask=raw.get("msa_attention_mask"),
        num_loops=n_loops,
        lm_mask_pct=None,
        msa_max_depth=1024,
        msa_column_mask_rate=0.1,
        msa_subsample_at_inference=True,
        use_trunk_z=True,
    )

    return {
        "seq": seq,
        "L": len(seq),
        "raw": raw,
        # latents to interpolate
        "x_inputs": x_inputs,  # [1, L, 451]
        "z": z,  # [1, L, L, 256]
        # scaffold conditioning for the diffusion + confidence heads
        "rel_pos": rel_pos,
        "token_bonds_enc": token_bonds_enc,
        "res_type_oh": res_type_oh,
        "ref_element_oh": ref_element_oh,
        "ref_atom_name_chars_oh": ref_atom_name_chars_oh,
        "atom_to_token": atom_to_token,
        "atm_mask": atm_mask_p,
    }


def pad_single(x: torch.Tensor, L: int) -> torch.Tensor:
    """Zero-pad/truncate a single latent [1, l, d] to length L along the token axis."""
    l = x.shape[1]
    if l == L:
        return x
    if l > L:
        return x[:, :L]
    out = x.new_zeros((x.shape[0], L, x.shape[2]))
    out[:, :l] = x
    return out


def pad_pair(z: torch.Tensor, L: int) -> torch.Tensor:
    """Zero-pad/truncate a pair latent [1, l, l, d] to [1, L, L, d]."""
    l = z.shape[1]
    if l == L:
        return z
    if l > L:
        return z[:, :L, :L]
    out = z.new_zeros((z.shape[0], L, L, z.shape[3]))
    out[:, :l, :l] = z
    return out


def lerp(a: torch.Tensor, b: torch.Tensor, alpha: float) -> torch.Tensor:
    return (1.0 - alpha) * a + alpha * b


@torch.inference_mode()
def run_diffusion(
    model,
    *,
    z_trunk: torch.Tensor,
    s_inputs: torch.Tensor,
    scaffold: dict,
    num_sampling_steps: int | None,
    seed: int,
) -> dict:
    """Run the diffusion structure head + confidence head on given latents.

    All conditioning except ``z_trunk`` / ``s_inputs`` comes from ``scaffold``.
    """
    raw = scaffold["raw"]
    torch.manual_seed(seed)

    structure_output = model.structure_head.sample(
        z_trunk=z_trunk,
        s_inputs=s_inputs,
        s_trunk=None,
        relative_position_encoding=scaffold["rel_pos"],
        ref_pos=raw["ref_pos"],
        ref_charge=raw["ref_charge"],
        ref_mask=scaffold["atm_mask"],
        ref_element=scaffold["ref_element_oh"],
        ref_atom_name_chars=scaffold["ref_atom_name_chars_oh"],
        ref_space_uid=raw["ref_space_uid"],
        tok_idx=scaffold["atom_to_token"],
        asym_id=raw["asym_id"],
        residue_index=raw["residue_index"],
        entity_id=raw["entity_id"],
        token_index=raw["token_index"],
        sym_id=raw["sym_id"],
        token_attention_mask=raw["token_attention_mask"],
        num_diffusion_samples=1,
        num_sampling_steps=num_sampling_steps,
    )
    sample_coords = structure_output["sample_atom_coords"]

    conf = model.confidence_head(
        s_inputs=s_inputs.detach(),
        z=z_trunk.detach().float(),
        x_pred=sample_coords.detach(),
        distogram_atom_idx=raw["distogram_atom_idx"],
        token_attention_mask=raw["token_attention_mask"],
        atom_to_token=scaffold["atom_to_token"],
        atom_attention_mask=scaffold["atm_mask"],
        asym_id=raw["asym_id"],
        mol_type=raw["mol_type"],
        num_diffusion_samples=1,
        relative_position_encoding=scaffold["rel_pos"].detach(),
        token_bonds_encoding=scaffold["token_bonds_enc"].detach(),
    )

    # Assemble an output dict compatible with output_to_pdb (original feats).
    out = {"sample_atom_coords": sample_coords, "plddt": conf["plddt"]}
    for k in (
        "res_type",
        "atom_to_token",
        "ref_atom_name_chars",
        "atom_attention_mask",
        "token_attention_mask",
        "residue_index",
    ):
        out[k] = raw[k]
    return {"pdb_output": out, "confidence": conf}


def summarise_confidence(conf: dict) -> dict:
    summary = {}
    for key in ("complex_plddt", "complex_iplddt", "ptm", "iptm"):
        if key in conf:
            summary[key] = float(conf[key].detach().float().reshape(-1)[0].cpu())
    if "plddt" in conf:
        plddt = conf["plddt"].detach().float().cpu().reshape(-1)
        summary["mean_plddt"] = float(plddt.mean())
        summary["plddt"] = plddt.tolist()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_id", default="biohub/ESMFold2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out_root", default=_DEFAULT_OUT)
    ap.add_argument("--steps", type=int, default=21, help="number of interp steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_sampling_steps", type=int, default=None)
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["single", "pair", "both"],
        choices=["single", "pair", "both"],
    )
    ap.add_argument(
        "--source_seq", default=SEQ_1EZF_DOMAIN, help="alpha=0 latent source (1ezf)"
    )
    ap.add_argument(
        "--scaffold_seq", default=SEQ_1JZD, help="alpha=1 & fixed atom scaffold (1jzd)"
    )
    ap.add_argument("--source_name", default="1ezf")
    ap.add_argument("--scaffold_name", default="1jzd")
    ap.add_argument("--save_latents", action="store_true")
    args = ap.parse_args()

    device = args.device
    print(f"Loading model {args.model_id} on {device} ...", flush=True)
    model = load_model(args.model_id, device)

    print(
        f"Running trunk: source={args.source_name} (L={len(args.source_seq)}), "
        f"scaffold={args.scaffold_name} (L={len(args.scaffold_seq)})",
        flush=True,
    )
    src = run_trunk(model, args.source_seq, device)  # alpha=0 latent source
    scf = run_trunk(model, args.scaffold_seq, device)  # alpha=1 + fixed scaffold

    L = scf["L"]
    # Latents aligned to the scaffold length L.
    zA = pad_pair(src["z"].float(), L)
    zB = scf["z"].float()
    xA = pad_single(src["x_inputs"].float(), L)
    xB = scf["x_inputs"].float()

    if args.save_latents:
        emb_dir = os.path.join(args.out_root, "embeddings")
        os.makedirs(emb_dir, exist_ok=True)
        torch.save(
            {"z": src["z"].cpu(), "x_inputs": src["x_inputs"].cpu(), "seq": src["seq"]},
            os.path.join(emb_dir, f"{args.source_name}.pt"),
        )
        torch.save(
            {"z": scf["z"].cpu(), "x_inputs": scf["x_inputs"].cpu(), "seq": scf["seq"]},
            os.path.join(emb_dir, f"{args.scaffold_name}.pt"),
        )

    alphas = [i / (args.steps - 1) for i in range(args.steps)]

    for mode in args.modes:
        mode_dir = os.path.join(args.out_root, f"interpolation_{mode}")
        struct_dir = os.path.join(mode_dir, "structures")
        conf_dir = os.path.join(mode_dir, "confidence")
        os.makedirs(struct_dir, exist_ok=True)
        os.makedirs(conf_dir, exist_ok=True)

        for i, alpha in enumerate(alphas):
            if mode == "pair":
                z_i, s_i = lerp(zA, zB, alpha), xB
            elif mode == "single":
                z_i, s_i = zB, lerp(xA, xB, alpha)
            else:  # both
                z_i, s_i = lerp(zA, zB, alpha), lerp(xA, xB, alpha)

            z_i = z_i.to(scf["z"].dtype)
            s_i = s_i.to(scf["x_inputs"].dtype)

            res = run_diffusion(
                model,
                z_trunk=z_i,
                s_inputs=s_i,
                scaffold=scf,
                num_sampling_steps=args.num_sampling_steps,
                seed=args.seed,
            )

            pdb_str = model.output_to_pdb(res["pdb_output"])
            pdb_path = os.path.join(struct_dir, f"step_{i}.pdb")
            with open(pdb_path, "w") as fh:
                fh.write(pdb_str)

            summary = summarise_confidence(res["confidence"])
            summary.update(
                {
                    "mode": mode,
                    "step": i,
                    "alpha": alpha,
                    "source": args.source_name,
                    "scaffold": args.scaffold_name,
                    "model": pdb_path,
                }
            )
            with open(os.path.join(conf_dir, f"step_{i}.json"), "w") as fh:
                json.dump(summary, fh, indent=2)

            print(
                f"[{mode}] step {i:2d}/{args.steps - 1} alpha={alpha:.3f} "
                f"pLDDT={summary.get('mean_plddt', float('nan')):.3f} "
                f"pTM={summary.get('ptm', float('nan')):.3f}",
                flush=True,
            )

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
