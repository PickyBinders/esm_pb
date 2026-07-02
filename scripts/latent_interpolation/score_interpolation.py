#!/usr/bin/env python
"""Score the smoothness of an ESMFold2 latent-interpolation trajectory.

Because every interpolation step is built on the SAME fixed atom/token scaffold
(the scaffold sequence, e.g. 1jzd), all step structures share an identical
residue ordering. CA atoms therefore correspond 1:1 by index across steps, so
TM-score / RMSD need no sequence alignment.

For each mode (single/pair/both) we report, per step:
  * rmsd_to_first / tm_to_first   (vs step 0  == source-latent end)
  * rmsd_to_last  / tm_to_last    (vs last step == scaffold-native end)
  * rmsd_prev                      (vs the previous step; small == smooth)

Outputs a CSV per mode plus a combined summary JSON. Optionally compares to an
external reference PDB (index-based if same length, else CA-by-CA truncated).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import numpy as np

_DEFAULT_OUT = (
    "/scicore/home/schwede/follon0000/esmfold2_benchmarking/"
    "latent_interpolation/output"
)


def parse_ca(pdb_path: str) -> np.ndarray:
    """Return [N, 3] CA coordinates in file order."""
    coords = []
    with open(pdb_path) as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                coords.append(
                    (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                )
    return np.asarray(coords, dtype=np.float64)


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    Pc = P - P.mean(0)
    Qc = Q - Q.mean(0)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    Pr = Pc @ R.T
    return float(np.sqrt(((Pr - Qc) ** 2).sum() / P.shape[0]))


def tm_score(P: np.ndarray, Q: np.ndarray, l_ref: int | None = None) -> float:
    """TM-score of P onto Q (index-based correspondence, Kabsch superposition)."""
    n = min(len(P), len(Q))
    P, Q = P[:n], Q[:n]
    Pc = P - P.mean(0)
    Qc = Q - Q.mean(0)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    Pr = Pc @ R.T
    di = np.sqrt(((Pr - Qc) ** 2).sum(1))
    L = l_ref if l_ref else n
    d0 = 1.24 * (max(L, 19) - 15) ** (1.0 / 3.0) - 1.8
    return float((1.0 / (1.0 + (di / d0) ** 2)).sum() / L)


def score_mode(mode_dir: str, ref_ca: np.ndarray | None) -> list[dict]:
    struct_dir = os.path.join(mode_dir, "structures")
    steps = sorted(
        glob.glob(os.path.join(struct_dir, "step_*.pdb")),
        key=lambda p: int(os.path.basename(p)[5:-4]),
    )
    if not steps:
        return []
    cas = [parse_ca(p) for p in steps]
    first, last = cas[0], cas[-1]
    rows = []
    for i, (p, ca) in enumerate(zip(steps, cas)):
        row = {
            "step": i,
            "rmsd_to_first": kabsch_rmsd(ca, first),
            "rmsd_to_last": kabsch_rmsd(ca, last),
            "tm_to_first": tm_score(ca, first),
            "tm_to_last": tm_score(ca, last),
            "rmsd_prev": kabsch_rmsd(ca, cas[i - 1]) if i > 0 else 0.0,
            "pdb": p,
        }
        if ref_ca is not None:
            row["rmsd_to_ref"] = kabsch_rmsd(ca[: len(ref_ca)], ref_ca[: len(ca)])
            row["tm_to_ref"] = tm_score(ca, ref_ca, l_ref=len(ref_ca))
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out_root", default=_DEFAULT_OUT)
    ap.add_argument("--modes", nargs="+", default=["single", "pair", "both"])
    ap.add_argument("--ref_pdb", default=None, help="optional external reference PDB")
    args = ap.parse_args()

    ref_ca = parse_ca(args.ref_pdb) if args.ref_pdb else None
    summary = {}
    for mode in args.modes:
        mode_dir = os.path.join(args.out_root, f"interpolation_{mode}")
        rows = score_mode(mode_dir, ref_ca)
        if not rows:
            print(f"[{mode}] no structures found in {mode_dir}")
            continue
        csv_path = os.path.join(mode_dir, "scores.csv")
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        summary[mode] = rows
        max_prev = max(r["rmsd_prev"] for r in rows)
        print(
            f"[{mode}] {len(rows)} steps  max consecutive-step RMSD={max_prev:.3f} A "
            f"-> {csv_path}"
        )

    with open(os.path.join(args.out_root, "scores_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print("Wrote scores_summary.json")


if __name__ == "__main__":
    main()
