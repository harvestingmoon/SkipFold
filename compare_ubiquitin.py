#!/usr/bin/env python3
"""
Compare OpenFold3 predicted ubiquitin structure to experimental 1UBQ.
Uses biotite to parse CIF/PDB and tmtools for TM-score / Ca-RMSD.
"""
import sys
import urllib.request
import io
import numpy as np

import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import biotite.structure.io.pdb as pdb_io
import tmtools

PREDICTED_CIF = (
    "/home/ubuntu/openfold-3/openfoldkernels/openfold_output/"
    "ubiquitin/seed_42/ubiquitin_seed_42_sample_1_model.cif"
)
REFERENCE_PDB_ID = "1UBQ"


def fetch_pdb(pdb_id: str) -> struc.AtomArray:
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    print(f"Fetching {url} ...")
    with urllib.request.urlopen(url, timeout=30) as r:
        data = r.read().decode()
    f = pdb_io.PDBFile.read(io.StringIO(data))
    arr = pdb_io.get_structure(f, model=1)
    return arr[struc.filter_canonical_amino_acids(arr)]


def load_predicted(cif_path: str) -> struc.AtomArray:
    f = pdbx.CIFFile.read(cif_path)
    arr = pdbx.get_structure(f, model=1)
    return arr[struc.filter_canonical_amino_acids(arr)]


AA1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def ca_and_seq(arr: struc.AtomArray):
    ca = arr[arr.atom_name == "CA"]
    seq = "".join(AA1.get(r, "X") for r in ca.res_name)
    return ca.coord.astype(np.float64), seq


def align_and_score(pred: struc.AtomArray, ref: struc.AtomArray):
    pred_ca, pred_seq = ca_and_seq(pred)
    ref_ca,  ref_seq  = ca_and_seq(ref)

    n_pred = len(pred_ca)
    n_ref  = len(ref_ca)
    print(f"Predicted residues (Ca): {n_pred}  seq: {pred_seq}")
    print(f"Reference residues (Ca): {n_ref}   seq: {ref_seq}")

    n = min(n_pred, n_ref)
    p = pred_ca[:n]
    r = ref_ca[:n]
    ps = pred_seq[:n]
    rs = ref_seq[:n]

    # TM-score
    res = tmtools.tm_align(p, r, ps, rs)
    print(f"\nTM-score (normalised by ref len={n_ref}): {res.tm_norm_chain2:.4f}")
    print(f"TM-score (normalised by pred len={n_pred}): {res.tm_norm_chain1:.4f}")

    # Ca-RMSD after superposition
    p_rot = (res.u @ p.T).T + res.t
    rmsd = float(np.sqrt(np.mean(np.sum((p_rot - r) ** 2, axis=-1))))
    print(f"Ca-RMSD (first {n} residues, after superposition): {rmsd:.3f} Å")
    return res


if __name__ == "__main__":
    cif = sys.argv[1] if len(sys.argv) > 1 else PREDICTED_CIF
    pred = load_predicted(cif)
    ref  = fetch_pdb(REFERENCE_PDB_ID)
    align_and_score(pred, ref)
