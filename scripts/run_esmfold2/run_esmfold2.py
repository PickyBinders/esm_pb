"""ESMFold2 on a FASTA file or a folder of FASTAs (each FASTA = one complex, one chain per record).

Two stages, two subcommands:

  # 1. CPU stage: build a shared a3m dir for all chains with ONE colabfold_search (many threads, no GPU)
  python run_esmfold2.py msa   fastas/

  # 2. GPU stage: fold every FASTA, model loaded once; auto-uses the MSAs from stage 1 if present
  python run_esmfold2.py model fastas/

  # 3. GPU stage: score template PDB(s) with the confidence head (no diffusion)
  python run_esmfold2.py score decoys/1abc/*.pdb --fasta targets/1abc.fasta --mode minimal
  python run_esmfold2.py score decoys/1abc/ --fasta targets/1abc.fasta --mode trunk

By default `msa` writes to `<input>_msas` and `model` reads that same dir (MSA-conditioned, ESMFold2 model)
when it exists, else folds single-sequence with ESMFold2-Fast. A folder can be sharded across GPU array tasks
(--num_shards/--shard_index), loading the model once per shard.

Folding options: --num_loops, --num_sampling_steps, --num_seeds, --num_diffusion_samples, --model, --no_msa.
Melting: --lm_mask_pct (random LM residue masking; disables default lm_dropout when set).
Optional: --save_pae writes one JSON pAE matrix per output structure.
Optional: --save_distogram writes distogram logits + bin boundaries as <tag>_distogram.npz.
Optional: --save_interface_scores writes per-interface pLDDT/pAE and residue lists.
"""
import argparse, glob, hashlib, json, os, string, subprocess

import numpy as np

COLABFOLD_DB = "/scicore/home/schwede/durair0000/projects/alphabeta/colabfold_dbs/"
FASTA_EXT = ("*.fasta", "*.fa", "*.faa")


# ---------- shared helpers ----------
def read_fasta(path):
    """Return list of (header, sequence)."""
    seqs, name, buf = [], None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                if name is not None:
                    seqs.append((name, "".join(buf)))
                name, buf = (line[1:].split()[0] if line[1:].split() else line[1:]), []
            elif line:
                buf.append(line)
    if name is not None:
        seqs.append((name, "".join(buf)))
    return seqs


def list_pdbs(path):
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "*.pdb")))
    return [path]


def list_fastas(path):
    if os.path.isdir(path):
        return sorted(p for ext in FASTA_EXT for p in glob.glob(os.path.join(path, ext)))
    return [path]


def pae_to_matrix(pae_tensor):
    """Return a 2D pAE matrix from a model/decode pAE tensor."""
    pae = pae_tensor.float().cpu().numpy()
    if pae.ndim > 2:
        pae = pae.reshape(pae.shape[-2], pae.shape[-1])
    return pae


def distogram_contact_prob(logits, boundaries, contact_max=8.0):
    """P(pair distance < contact_max Å) from distogram logits [L, L, n_bins]."""
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    b = np.asarray(boundaries, dtype=np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    exp = np.exp(x)
    probs = exp / exp.sum(axis=-1, keepdims=True)
    return probs[..., b < contact_max].sum(-1).astype(np.float32)


def save_distogram_npz(path, logits, min_dist, max_dist):
    """Save distogram logits [L, L, n_bins] and linspace bin boundaries to .npz."""
    x = np.asarray(logits, dtype=np.float32)
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    boundaries = np.linspace(min_dist, max_dist, x.shape[-1] - 1, dtype=np.float32)
    np.savez_compressed(path, logits=x, boundaries=boundaries,
                        min_dist=np.float32(min_dist), max_dist=np.float32(max_dist))


def default_msa_dir(inp):
    inp = inp.rstrip("/")
    return (inp if os.path.isdir(inp) else os.path.splitext(inp)[0]) + "_msas"


def chain_ids(n):
    out = list(string.ascii_uppercase)
    i = 0
    while len(out) < n:
        out.append(string.ascii_uppercase[i // 26] + string.ascii_uppercase[i % 26]); i += 1
    return out[:n]


def seq_key(seq: str) -> str:
  s = seq.strip()
  if s.startswith("['") and s.endswith("']"):
    s = s[2:-2]
  return s.replace("-", "").upper()


def a3m_query(path):
    """First (query) sequence of an a3m, gaps/insertions stripped, uppercased."""
    seq = []
    with open(path) as f:
        next(f)
        for line in f:
            if line.startswith(">"):
                break
            seq.append(line.strip())
    return seq_key("".join(seq))


def existing_fold_outputs(out_struct, base, seed):
    """Return [(sample_index, cif_path), ...] for outputs already on disk."""
    multi = sorted(glob.glob(os.path.join(out_struct, f"{base}_seed{seed}_s*.cif")))
    if multi:
        out = []
        for path in multi:
            sample = int(os.path.basename(path).rsplit("_s", 1)[1].removesuffix(".cif"))
            out.append((sample, path))
        return out
    single = os.path.join(out_struct, f"{base}_seed{seed}.cif")
    return [(0, single)] if os.path.isfile(single) else []


def complex_to_pdb_string(complex_obj):
    """PDB string for a fold-result MolecularComplex (via ProteinComplex)."""
    return complex_obj.to_protein_complex().to_pdb_string()


def compute_interface_scores(pdb_string, plddt_per_res, pae_matrix, sequence):
    """Compute per-interface scores and residue lists from a PDB string."""
    chain_seqs = [s for s in sequence.split(":") if s.strip()]
    if len(chain_seqs) < 2:
        return {}

    chain_offsets = []
    offset = 0
    for s in chain_seqs:
        chain_offsets.append(offset)
        offset += len(s)

    res_coords = {}
    for line in pdb_string.splitlines():
        if not line.startswith("ATOM"):
            continue
        chain_id = line[21]
        resnum = int(line[22:26])
        x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        key = (chain_id, resnum)
        if key not in res_coords:
            res_coords[key] = []
        res_coords[key].append(np.array([x, y, z]))

    unique_chains = sorted(set(k[0] for k in res_coords))
    chain_to_offset = {}
    chain_min_resnum = {}
    for i, cid in enumerate(unique_chains):
        if i < len(chain_offsets):
            chain_to_offset[cid] = chain_offsets[i]
        chain_min_resnum[cid] = min(rn for c, rn in res_coords if c == cid)

    results = {}
    for ci in range(len(unique_chains)):
        for cj in range(ci + 1, len(unique_chains)):
            ca, cb = unique_chains[ci], unique_chains[cj]
            ofs_a, ofs_b = chain_to_offset.get(ca, 0), chain_to_offset.get(cb, 0)
            base_a, base_b = chain_min_resnum[ca], chain_min_resnum[cb]

            res_a = {k: v for k, v in res_coords.items() if k[0] == ca}
            res_b = {k: v for k, v in res_coords.items() if k[0] == cb}

            interface_global = set()
            contact_pairs_global = set()
            interface_residues_a = set()
            interface_residues_b = set()

            for (_, rn_a), atoms_a in res_a.items():
                for (_, rn_b), atoms_b in res_b.items():
                    in_contact = False
                    for coord_a in atoms_a:
                        for coord_b in atoms_b:
                            if np.linalg.norm(coord_a - coord_b) < 4.0:
                                in_contact = True
                                break
                        if in_contact:
                            break
                    if in_contact:
                        g_a = ofs_a + (rn_a - base_a)
                        g_b = ofs_b + (rn_b - base_b)
                        interface_global.add(g_a)
                        interface_global.add(g_b)
                        contact_pairs_global.add((g_a, g_b))
                        interface_residues_a.add(rn_a)
                        interface_residues_b.add(rn_b)

            i_res = sorted(interface_global)
            i_plddt = float(np.mean(plddt_per_res[i_res])) if i_res else None

            i_pae = None
            if contact_pairs_global and pae_matrix is not None:
                pae_vals = []
                for g_a, g_b in contact_pairs_global:
                    if g_a < pae_matrix.shape[0] and g_b < pae_matrix.shape[1]:
                        pae_vals.append(float(pae_matrix[g_a, g_b]))
                        pae_vals.append(float(pae_matrix[g_b, g_a]))
                if pae_vals:
                    i_pae = float(np.mean(pae_vals))

            key = f"{ca},{cb}"
            results[key] = {
                "interface_plddt": i_plddt,
                "interface_pae": i_pae,
                "n_interface_residues": len(i_res),
                "interface_residues": {
                    ca: sorted(int(r) for r in interface_residues_a),
                    cb: sorted(int(r) for r in interface_residues_b),
                },
            }

    return results


# ---------- stage 1: MSA ----------
def cmd_msa(args):
    files = list_fastas(args.input)
    uniq = {seq_key(s): True for f in files for _, s in read_fasta(f)}
    msa_dir = args.msa_dir or default_msa_dir(args.input)
    os.makedirs(msa_dir, exist_ok=True)
    print(f"{len(files)} FASTA(s) -> {len(uniq)} unique chain(s); a3m -> {msa_dir}", flush=True)

    combined = os.path.join(msa_dir, "_combined_queries.fasta")
    with open(combined, "w") as fh:
        for s in uniq:
            fh.write(f">{hashlib.md5(s.encode()).hexdigest()[:12]}\n{s}\n")
    print(f"[msa] colabfold_search ({args.threads} threads) {' '.join(args.colabfold)} ...", flush=True)
    subprocess.run(["colabfold_search", combined, args.colabfold_db, msa_dir,
                    "--threads", str(args.threads)] + args.colabfold, check=True)
    print(f"done: {len(glob.glob(os.path.join(msa_dir, '*.a3m')))} a3m in {msa_dir}", flush=True)


# ---------- stage 2: fold ----------
def cmd_model(args):
    import pandas as pd
    import torch
    from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model
    from esm.models.esmfold2 import ESMFold2InputBuilder, ProteinInput, StructurePredictionInput
    from esm.utils.msa.msa import MSA

    out_struct = os.path.join(args.output_dir, "structures")
    os.makedirs(out_struct, exist_ok=True)
    fastas = list(np.array_split(list_fastas(args.input), args.num_shards)[args.shard_index])

    suffix = "" if args.num_shards == 1 else f".shard{args.shard_index}"
    summary_path = os.path.join(args.output_dir, f"esmfold2_summary{suffix}.csv")
    prev_by_key = {}
    if args.skip_existing and os.path.isfile(summary_path):
        for r in pd.read_csv(summary_path).to_dict("records"):
            prev_by_key[(r["name"], int(r["seed"]), int(r.get("sample", 0)))] = r

    msa_dir = args.msa_dir or default_msa_dir(args.input)
    msa_on = (not args.no_msa) and os.path.isdir(msa_dir) and bool(glob.glob(os.path.join(msa_dir, "*.a3m")))
    by_query = {a3m_query(p): p for p in glob.glob(os.path.join(msa_dir, "*.a3m"))} if msa_on else {}
    model_id = args.model or ("biohub/ESMFold2" if msa_on else "biohub/ESMFold2-Fast")
    if args.dtype != "float32":
        print(f"Note: --dtype {args.dtype} ignored; ESMFold2 keeps float32 weights and uses "
              "CUDA bf16 autocast internally (full-model cast causes dtype errors).", flush=True)
        args.dtype = "float32"
    print(f"shard {args.shard_index+1}/{args.num_shards}: {len(fastas)} FASTA(s) | "
          f"MSA={'on ('+msa_dir+')' if msa_on else 'off'} | model={model_id}"
          + (f" | lm_mask_pct={args.lm_mask_pct}" if args.lm_mask_pct is not None else "")
          + (" | save_distogram" if args.save_distogram else "")
          + (" | skip_existing" if args.skip_existing else ""), flush=True)

    model = builder = None

    rows = []
    for fasta in fastas:
        chains = read_fasta(fasta)
        ids = chain_ids(len(chains))
        base = os.path.splitext(os.path.basename(fasta))[0]
        print(f"\n=== {base} ({len(chains)} chain(s)) ===", flush=True)
        seeds_to_run = []
        for seed in range(args.num_seeds):
            if args.skip_existing:
                existing = existing_fold_outputs(out_struct, base, seed)
                if existing:
                    print(f"  skip {base} seed{seed} ({len(existing)} structure(s) exist)", flush=True)
                    for sample, cif in existing:
                        key = (base, seed, sample)
                        rows.append(prev_by_key.get(key, {"name": base, "seed": seed, "sample": sample, "cif": cif}))
                    continue
            seeds_to_run.append(seed)
        if not seeds_to_run:
            continue
        if model is None:
            model = ESMFold2Model.from_pretrained(model_id).to(args.device, getattr(torch, args.dtype)).eval()
            ccd_path = os.environ.get("ESMCFOLD_CCD_PATH")
            if ccd_path and not os.path.isfile(ccd_path):
                raise FileNotFoundError(f"ESMCFOLD_CCD_PATH is set but not a file: {ccd_path}")
            builder = ESMFold2InputBuilder()
        proteins = []
        for cid, (_, seq) in zip(ids, chains):
            p = by_query.get(seq_key(seq)) if by_query else None
            msa = MSA.from_a3m(p, max_sequences=args.max_msa_seqs) if p else None
            proteins.append(ProteinInput(id=cid, sequence=seq, msa=msa))
        spi = StructurePredictionInput(sequences=proteins)
        fold_kwargs = dict(
            num_loops=args.num_loops,
            num_sampling_steps=args.num_sampling_steps,
            num_diffusion_samples=args.num_diffusion_samples,
        )
        if args.lm_mask_pct is not None:
            fold_kwargs["lm_mask_pct"] = args.lm_mask_pct
            fold_kwargs["lm_dropout"] = 0.0
        for seed in seeds_to_run:
            res = builder.fold(model, spi, seed=seed, **fold_kwargs)
            for k, r in enumerate(res if isinstance(res, list) else [res]):
                plddt = r.plddt.float().cpu().numpy().reshape(-1)
                plddt = plddt * 100.0 if plddt.max() <= 1.0 else plddt
                iptm = float(r.iptm) if getattr(r, "iptm", None) is not None else None
                tag = f"{base}_seed{seed}" + (f"_s{k}" if (isinstance(res, list) and len(res) > 1) else "")
                cif = os.path.join(out_struct, f"{tag}.cif")
                with open(cif, "w") as fh:
                    fh.write(r.complex.to_mmcif())
                pae_json = None
                pae = None
                if args.save_pae and getattr(r, "pae", None) is not None:
                    pae = r.pae.float().cpu().numpy()
                    if pae.ndim > 2:
                        pae = pae.reshape(pae.shape[-2], pae.shape[-1])
                    pae_json = os.path.join(out_struct, f"{tag}_pae.json")
                    with open(pae_json, "w") as fh:
                        json.dump({"pae": pae.tolist(), "max_pae": float(pae.max())}, fh)
                elif getattr(r, "pae", None) is not None and args.save_interface_scores:
                    # Needed for interface_pae in interface score output.
                    pae = r.pae.float().cpu().numpy()
                    if pae.ndim > 2:
                        pae = pae.reshape(pae.shape[-2], pae.shape[-1])

                interface_scores_json = None
                if args.save_interface_scores:
                    sequence_colon = ":".join(seq for _, seq in chains)
                    pdb_string = complex_to_pdb_string(r.complex)
                    interface_scores = compute_interface_scores(pdb_string, plddt, pae, sequence_colon)
                    interface_scores_json = os.path.join(out_struct, f"{tag}_interface_scores.json")
                    with open(interface_scores_json, "w") as fh:
                        json.dump(interface_scores, fh, indent=2)
                distogram_npz = None
                if args.save_distogram and getattr(r, "distogram", None) is not None:
                    ch = model.config.confidence_head
                    distogram_npz = os.path.join(out_struct, f"{tag}_distogram.npz")
                    save_distogram_npz(distogram_npz, r.distogram.numpy(), ch.min_dist, ch.max_dist)
                elif args.save_distogram:
                    print(f"  warning: {tag} has no distogram; skipped distogram save", flush=True)
                mean_pae = (round(float(pae_to_matrix(r.pae).mean()), 2)
                            if getattr(r, "pae", None) is not None else None)
                row = {"name": base, "seed": seed, "sample": k, "n_chains": len(chains),
                       "total_L": sum(len(s) for _, s in chains),
                       "mean_plddt": round(float(plddt.mean()), 2), "ptm": round(float(r.ptm), 3),
                       "iptm": round(iptm, 3) if iptm is not None else None,
                       "mean_pae": mean_pae, "cif": cif,
                       "pae_json": pae_json, "interface_scores_json": interface_scores_json,
                       "distogram_npz": distogram_npz}
                if args.lm_mask_pct is not None:
                    row["lm_mask_pct"] = args.lm_mask_pct
                rows.append(row)
                print(f"  {tag}: meanpLDDT={rows[-1]['mean_plddt']} pTM={rows[-1]['ptm']} ipTM={rows[-1]['iptm']}",
                      flush=True)

    if model is None:
        print(f"\nall {len(fastas)} FASTA(s) skipped (outputs already exist)", flush=True)
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    print(f"\nwrote {len(rows)} structure(s) + esmfold2_summary{suffix}.csv to {args.output_dir}", flush=True)


# ---------- stage 3: score ----------
def cmd_score(args):
    import pandas as pd
    import torch
    from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model
    from esm.models.esmfold2 import ESMFold2InputBuilder, ProteinInput, StructurePredictionInput

    pdbs = list_pdbs(args.input)
    if not pdbs:
        raise SystemExit(f"No PDB files found under {args.input}")

    chains = read_fasta(args.fasta)
    ids = chain_ids(len(chains))
    proteins = [
        ProteinInput(id=cid, sequence=seq) for cid, (_, seq) in zip(ids, chains)
    ]
    spi = StructurePredictionInput(sequences=proteins)
    use_trunk_z = args.mode == "trunk"
    backbone_only = not args.all_atoms
    model_id = args.model or "biohub/ESMFold2-Fast"
    if args.dtype != "float32":
        print(f"Note: --dtype {args.dtype} ignored; ESMFold2 keeps float32 weights and uses "
              "CUDA bf16 autocast internally (full-model cast causes dtype errors).", flush=True)
        args.dtype = "float32"

    os.makedirs(args.output_dir, exist_ok=True)
    suffix = "" if args.num_shards == 1 else f".shard{args.shard_index}"
    summary_path = os.path.join(args.output_dir, f"esmfold2_scores{suffix}.csv")
    prev_by_name = {}
    if args.skip_existing and os.path.isfile(summary_path):
        for r in pd.read_csv(summary_path).to_dict("records"):
            prev_by_name[r["name"]] = r

    if args.num_shards > 1:
        pdbs = list(np.array_split(pdbs, args.num_shards)[args.shard_index])

    offline = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    print(
        f"shard {args.shard_index+1}/{args.num_shards}: {len(pdbs)} PDB(s) | "
        f"mode={args.mode} | backbone_only={backbone_only} | model={model_id}"
        + (" | save_pae_json" if args.save_pae else "")
        + (" | save_plddt" if args.save_plddt else "")
        + (" | skip_existing" if args.skip_existing else ""),
        flush=True,
    )

    model = builder = None
    rows = []
    for pdb_path in pdbs:
        base = os.path.splitext(os.path.basename(pdb_path))[0]
        if args.skip_existing:
            out_json = os.path.join(args.output_dir, f"{base}.score.json")
            if os.path.isfile(out_json):
                print(f"  skip {base} (exists)", flush=True)
                if base in prev_by_name:
                    rows.append(prev_by_name[base])
                continue
        if model is None:
            model = ESMFold2Model.from_pretrained(
                model_id, local_files_only=offline
            ).to(args.device, getattr(torch, args.dtype)).eval()
            ccd_path = os.environ.get("ESMCFOLD_CCD_PATH")
            if ccd_path and not os.path.isfile(ccd_path):
                raise FileNotFoundError(f"ESMCFOLD_CCD_PATH is set but not a file: {ccd_path}")
            builder = ESMFold2InputBuilder()

        res = builder.score(
            model,
            spi,
            pdb_path,
            use_trunk_z=use_trunk_z,
            backbone_only=backbone_only,
            num_loops=args.num_loops,
            complex_id=base,
        )
        plddt = res.plddt.float().cpu().numpy().reshape(-1)
        plddt = plddt * 100.0 if plddt.max() <= 1.0 else plddt
        row = {
            "pdb": pdb_path,
            "name": base,
            "mode": args.mode,
            "backbone_only": backbone_only,
            "mean_plddt": round(float(plddt.mean()), 2),
            "ptm": round(float(res.ptm), 4) if res.ptm is not None else None,
            "iptm": round(float(res.iptm), 4) if res.iptm is not None else None,
        }
        if args.save_plddt:
            row["plddt"] = [round(float(x), 2) for x in plddt.tolist()]
        if getattr(res, "pae", None) is not None:
            pae = pae_to_matrix(res.pae)
            row["mean_pae"] = round(float(pae.mean()), 2)
            if args.save_pae:
                pae_json = os.path.join(args.output_dir, f"{base}_pae.json")
                with open(pae_json, "w") as fh:
                    json.dump({"pae": pae.tolist(), "max_pae": float(pae.max())}, fh)
                row["pae_json"] = pae_json
        rows.append(row)
        out_json = os.path.join(args.output_dir, f"{base}.score.json")
        with open(out_json, "w") as fh:
            json.dump(row, fh, indent=2)
        print(
            f"  {base}: pTM={row['ptm']} meanpLDDT={row['mean_plddt']}"
            + (f" meanpAE={row['mean_pae']}" if "mean_pae" in row else ""),
            flush=True,
        )

    if model is None:
        print(f"\nall {len(pdbs)} PDB(s) skipped (outputs already exist)", flush=True)
    elif rows:
        if os.path.isfile(summary_path):
            prev = pd.read_csv(summary_path).to_dict("records")
            known = {r["name"] for r in rows}
            rows = [r for r in prev if r["name"] not in known] + rows
        pd.DataFrame(rows).to_csv(summary_path, index=False)
    print(f"\nwrote scores to {args.output_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("msa", help="CPU: build shared a3m dir via colabfold_search")
    m.add_argument("input", help="FASTA file or folder")
    m.add_argument("--msa_dir", default=None, help="output a3m dir (default: <input>_msas)")
    m.add_argument("--colabfold_db", default=COLABFOLD_DB)
    m.add_argument("--threads", type=int, default=64)
    m.add_argument("--colabfold", nargs=argparse.REMAINDER, default=[],
                   help="extra args forwarded to colabfold_search (must come last), "
                        "e.g. --colabfold --use-env 0  (UniRef-only: faster, far less RAM)")
    m.set_defaults(func=cmd_msa)

    f = sub.add_parser("model", help="GPU: fold FASTAs (auto-uses <input>_msas if present)")
    f.add_argument("input", help="FASTA file or folder (each FASTA = one complex)")
    f.add_argument("--output_dir", default=None, help="default: <input>_esmfold2")
    f.add_argument("--msa_dir", default=None, help="a3m dir (default: <input>_msas)")
    f.add_argument("--no_msa", action="store_true", help="force single-sequence even if MSAs exist")
    f.add_argument("--model", default=None, help="default: ESMFold2-Fast, or ESMFold2 when MSA on")
    f.add_argument("--num_loops", type=int, default=3)
    f.add_argument("--num_sampling_steps", type=int, default=50)
    f.add_argument("--num_seeds", type=int, default=1)
    f.add_argument("--num_diffusion_samples", type=int, default=1)
    f.add_argument("--lm_mask_pct", type=float, default=None,
                   help="fraction of residues randomly masked in LM input (melting); "
                        "disables default lm_dropout when set")
    f.add_argument("--num_shards", type=int, default=1, help="split FASTA list across GPU array tasks")
    f.add_argument("--shard_index", type=int, default=0)
    f.add_argument("--skip_existing", action="store_true",
                   help="skip folding when output CIF(s) already exist in structures/")
    f.add_argument("--save_pae", action="store_true",
                   help="save pAE matrix JSON per output structure as <tag>_pae.json")
    f.add_argument("--save_distogram", action="store_true",
                   help="save distogram logits + bin boundaries as <tag>_distogram.npz")
    f.add_argument("--save_interface_scores", action="store_true",
                   help="save per-interface scores and residues as <tag>_interface_scores.json")
    f.add_argument("--max_msa_seqs", type=int, default=16384)
    f.add_argument("--device", default="cuda:0")
    f.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"],
                   help="kept for compatibility; non-float32 is ignored (model uses internal bf16 autocast)")
    f.set_defaults(func=cmd_model)

    s = sub.add_parser("score", help="GPU: score PDB template(s) with confidence head only")
    s.add_argument("input", help="PDB file or folder of PDBs")
    s.add_argument("--fasta", required=True, help="FASTA defining the sequence(s) in the template")
    s.add_argument("--output_dir", default=None, help="default: <input>_scores")
    s.add_argument("--mode", choices=["minimal", "trunk"], default="minimal",
                   help="minimal: embedder+confidence; trunk: run pair trunk then confidence")
    s.add_argument("--all_atoms", action="store_true",
                   help="map all heavy atoms from PDB (default: backbone N/CA/C/O only)")
    s.add_argument("--model", default=None, help="default: biohub/ESMFold2-Fast")
    s.add_argument("--num_loops", type=int, default=3, help="trunk loops when --mode trunk")
    s.add_argument("--num_shards", type=int, default=1)
    s.add_argument("--shard_index", type=int, default=0)
    s.add_argument("--skip_existing", action="store_true",
                   help="skip when <name>.score.json already exists")
    s.add_argument("--save_pae", action="store_true",
                   help="also write full pAE matrix JSON as <name>_pae.json (default: mean_pae in CSV only)")
    s.add_argument("--save_plddt", action="store_true",
                   help="include per-residue pLDDT list in <name>.score.json")
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"],
                   help="kept for compatibility; non-float32 is ignored (model uses internal bf16 autocast)")
    s.set_defaults(func=cmd_score)

    args = ap.parse_args()
    if args.cmd == "model" and args.output_dir is None:
        args.output_dir = (args.input.rstrip("/") if os.path.isdir(args.input)
                           else os.path.splitext(args.input)[0]) + "_esmfold2"
    if args.cmd == "score" and args.output_dir is None:
        args.output_dir = (args.input.rstrip("/") if os.path.isdir(args.input)
                           else os.path.splitext(args.input)[0]) + "_scores"
    args.func(args)


if __name__ == "__main__":
    main()
