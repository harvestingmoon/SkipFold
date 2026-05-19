"""
CASP16 Ablation Study — Accuracy Test
======================================
Filters CASP16 regular-category proteins with sequence length > 512,
then runs OpenFold3 inference under four configurations:

  1. Baseline     : exact TMU, no FA4
  2. FA4-only     : FA4 triangle attention, exact TMU
  3. SAD-HODLR    : Shifted Anchor-Dilated HODLR d=4, no FA4
  4. SAD-HODLR+FA4: SAD-HODLR d=4 + FA4 triangle attention

Metrics collected per target × config:
  - mean pLDDT (from confidences JSON, sample 1)
  - Cα RMSD vs Baseline (Kabsch-aligned, gemmi)
  - TM-score vs Baseline (fold-level, length-independent)
  - lDDT vs Baseline (local Distance Difference Test, global + per-residue)
  - GDT-TS vs Baseline (Global Distance Test Total Score)

Usage:
  cd /home/ubuntu/openfold-3/openfoldkernels
  source ~/miniconda3/bin/activate kernel
  python3 tests/accuracy_test.py [--max-targets N] [--out-dir DIR]
  python3 tests/accuracy_test.py --diverse 3                         # 3 diverse targets
  python3 tests/accuracy_test.py --targets T0271s6,T0240,T0218        # specific targets

# All 39 targets >= 512 residues — takes ~hours
python3 tests/accuracy_test.py --min-len 513 --max-targets 39 --out-dir ./casp16_sad_ablation

# Top 3 shortest (fastest test): T1228v1 (545), T0271s6 (587), T1239v1 (620)
python3 tests/accuracy_test.py --min-len 513 --max-targets 3 --out-dir ./casp16_sad_ablation

# Specific targets you know work:
python3 tests/accuracy_test.py --targets T0271s6,T0272s6,T0240 --out-dir ./casp16_sad_ablation

"""

import argparse
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import gemmi
import numpy as np

SCRIPT_DIR   = Path(__file__).resolve().parent.parent        # openfoldkernels/
RUNNER_SH    = SCRIPT_DIR / "run_openfold_kernels.sh"
CASP16_DIR   = Path(
    "~/.cache/huggingface/hub/datasets--center4casp--CASP16/"
    "snapshots/303799ec56d4830381c0527792e49ba4d105995a"
).expanduser()
PRED_REGULAR = CASP16_DIR / "predictions" / "regular"

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

CONFIGS = [
    {
        "name": "baseline",
        "label": "Baseline (exact TMU, no FA4)",
        "env": {"OF3_USE_FA4": "false", "OF3_USE_HODLR": "false"},
    },
    {
        "name": "fa4_only",
        "label": "FA4-only (exact TMU, no approximation)",
        "env": {"OF3_USE_FA4": "true", "OF3_USE_HODLR": "false"},
    },
    {
        "name": "sad_hodlr",
        "label": "SAD-HODLR d=2 (no FA4)",
        "env": {"OF3_USE_FA4": "false", "OF3_USE_HODLR": "true",
                "OF3_USE_SAD_HODLR": "true",
                "OF3_SAD_DILATION": "2",
                "OF3_SAD_ANCHOR_WIDTH": "16",
                "OF3_USE_NYSTROM": "false"},
    },
    {
        "name": "sad_hodlr_fa4",
        "label": "SAD-HODLR d=2 + FA4",
        "env": {"OF3_USE_FA4": "true", "OF3_USE_HODLR": "true",
                "OF3_USE_SAD_HODLR": "true",
                "OF3_SAD_DILATION": "2",
                "OF3_SAD_ANCHOR_WIDTH": "16",
                "OF3_USE_NYSTROM": "false"},
    },
    {
        "name": "cueq_graph",
        "label": "cuEquivariance + GraphBuckets (48-block, no FP8)",
        "env": {"OF3_USE_FA4": "true",
                "OF3_USE_HODLR": "false",
                "OF3_USE_NYSTROM": "false",
                "OF3_USE_SAD_HODLR": "false",
                "OF3_USE_CUEQ": "true",
                "OF3_USE_GRAPH_BUCKETS": "true",
                "OF3_GRAPH_MIN_TOKENS": "128",
                "OF3_GRAPH_MAX_TOKENS": "2048",
                "OF3_GRAPH_MODE": "per-block",
                "OF3_SUPERBLOCK_SIZE": "4",
                "OF3_USE_FP8_TRANSITION": "false"},
    },
    {
        "name": "cueq_graph_fp8",
        "label": "cuEquivariance + GraphBuckets + FP8 + Profile",
        "env": {"OF3_USE_FA4": "true",
                "OF3_USE_HODLR": "false",
                "OF3_USE_NYSTROM": "false",
                "OF3_USE_SAD_HODLR": "false",
                "OF3_USE_CUEQ": "true",
                "OF3_USE_GRAPH_BUCKETS": "true",
                "OF3_GRAPH_MIN_TOKENS": "128",
                "OF3_GRAPH_MAX_TOKENS": "2048",
                "OF3_GRAPH_MODE": "per-block",
                "OF3_SUPERBLOCK_SIZE": "4",
                "OF3_USE_FP8_TRANSITION": "true",
                "OF3_PROFILE": "true"},
    },
    {
        "name": "cueq",
        "label": "cuEquivariance (BF16, eager, no FP8)",
        "env": {"OF3_USE_FA4": "true",
                "OF3_USE_HODLR": "false",
                "OF3_USE_NYSTROM": "false",
                "OF3_USE_SAD_HODLR": "false",
                "OF3_USE_CUEQ": "true",
                "OF3_USE_GRAPH_BUCKETS": "false",
                "OF3_USE_FP8_TRANSITION": "false"},
    },
]



def extract_sequence_from_archive(tar_path: Path) -> tuple[str, str]:
    """Return (sequence, first_member_name) from a CASP prediction archive."""
    with tarfile.open(tar_path, "r:gz") as tf:
        members = [m for m in tf.getmembers() if not m.isdir()]
        if not members:
            return "", ""
        m = members[0]
        f = tf.extractfile(m)
        if f is None:
            return "", ""
        content = f.read().decode("latin-1")
        residues: dict[int, str] = {}
        for line in content.splitlines():
            if line.startswith("ATOM") and " CA " in line:
                try:
                    resnum = int(line[22:26])
                    resname = line[17:20].strip()
                    residues[resnum] = AA3TO1.get(resname, "X")
                except (ValueError, IndexError):
                    pass
        seq = "".join(residues[k] for k in sorted(residues))
        return seq, m.name


def get_casp16_targets(min_len: int = 513) -> list[dict]:
    """Scan CASP16 regular targets and return those with len >= min_len."""
    targets = []
    for fname in sorted(PRED_REGULAR.iterdir()):
        if not fname.name.endswith(".tar.gz"):
            continue
        target_id = fname.name.replace(".tar.gz", "")
        try:
            seq, _ = extract_sequence_from_archive(fname)
            if len(seq) >= min_len:
                targets.append({"id": target_id, "seq": seq, "length": len(seq)})
        except Exception as e:
            print(f"  [warn] {target_id}: {e}")
    return sorted(targets, key=lambda t: t["length"])


def make_query_json(target_id: str, sequence: str, out_path: Path) -> None:
    """Write a minimal OF3 query JSON for a single-chain protein."""
    query = {
        "queries": {
            target_id: {
                "chains": [
                    {
                        "molecule_type": "protein",
                        "chain_ids": ["A"],
                        "sequence": sequence,
                    }
                ]
            }
        }
    }
    out_path.write_text(json.dumps(query, indent=2))


def run_config(
    query_json: Path,
    config: dict,
    out_dir: Path,
    msa_server: bool = True,
) -> bool:
    """Run one inference config. Returns True on success."""
    env = os.environ.copy()
    env.update(config["env"])
    env["OF3_MSA_SERVER"] = "true" if msa_server else "false"
    env["OF3_OUTPUT"] = str(out_dir)

    cmd = ["bash", str(RUNNER_SH), str(query_json)]
    print(f"    → {config['label']}")
    print(f"      FA4={config['env'].get('OF3_USE_FA4','?')}  "
          f"SAD={config['env'].get('OF3_USE_SAD_HODLR','?')}  "
          f"SAD-d={config['env'].get('OF3_SAD_DILATION','?')}  "
          f"CUEQ={config['env'].get('OF3_USE_CUEQ','?')}  "
          f"Graph={config['env'].get('OF3_USE_GRAPH_BUCKETS','?')}  "
            f"GraphMode={config['env'].get('OF3_GRAPH_MODE','?')}  "
            f"GraphRange={config['env'].get('OF3_GRAPH_MIN_TOKENS','?')}..{config['env'].get('OF3_GRAPH_MAX_TOKENS','?')}  "
          f"FP8={config['env'].get('OF3_USE_FP8_TRANSITION','?')}")
    print(f"      output: {out_dir}")
    sys.stdout.flush()

    result = subprocess.run(
        cmd,
        env=env,
        cwd=str(SCRIPT_DIR),
    )
    if result.returncode != 0:
        print(f"    [ERROR] Config '{config['name']}' failed (exit {result.returncode})")
        return False
    return True


def find_sample1_cif(results_dir: Path, target_id: str) -> Path | None:
    """Find the sample_1 CIF file under results_dir/target_id/seed_*/.
    Verifies the target_id appears in the filename to avoid cross-target matches."""
    for pattern in [
        f"{target_id}/seed_*/*_sample_1_model.cif",
        f"{target_id}/seed_*/*_sample_*_model.cif",
        "*/seed_*/*_sample_1_model.cif",
        "*/seed_*/*_sample_*_model.cif",
    ]:
        for cif in sorted(results_dir.glob(pattern)):
            if target_id in cif.stem:
                return cif
    return None


def find_confidences_json(results_dir: Path, target_id: str) -> Path | None:
    """Find sample_1 confidences JSON under results_dir/target_id/seed_*/.
    Verifies the target_id appears in the filename."""
    for pattern in [
        f"{target_id}/seed_*/*_sample_1_confidences.json",
        f"{target_id}/seed_*/*_sample_*_confidences.json",
        "*/seed_*/*_sample_1_confidences.json",
        "*/seed_*/*_sample_*_confidences.json",
    ]:
        for jf in sorted(results_dir.glob(pattern)):
            if target_id in jf.stem:
                return jf
    return None


def mean_plddt(conf_json: Path) -> float | None:
    """Return mean pLDDT from a confidences JSON file."""
    try:
        with open(conf_json) as f:
            data = json.load(f)
        scores = data.get("plddt", [])
        return float(np.mean(scores)) if scores else None
    except Exception:
        return None


# ─── Shared Cα parsing + Kabsch ─────────────────────────────────────────────

def _get_ca_coords(path: Path) -> dict[tuple, np.ndarray]:
    """Return dict of (chain_name, residue_number) → Cα [x,y,z]."""
    st = gemmi.read_structure(str(path))
    coords: dict[tuple, np.ndarray] = {}
    for model in st:
        for chain in model:
            for res in chain:
                for atom in res:
                    if atom.name == "CA":
                        key = (chain.name, res.seqid.num)
                        coords[key] = np.array(atom.pos.tolist())
        break  # first model only
    return coords


def _kabsch_align(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Return Q rotated+translated to best align with P (Kabsch algorithm).

    P, Q: [N, 3] arrays.  Returns Q_aligned with same shape.
    """
    centroid_p = P.mean(axis=0)
    centroid_q = Q.mean(axis=0)
    P_c = P - centroid_p
    Q_c = Q - centroid_q
    H = Q_c.T @ P_c                           # [3, 3] cross-covariance
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T  # [3, 3] rotation matrix
    return (R @ Q_c.T).T + centroid_p         # rotated Q, centred on P


def _common_ca(cif_a: Path, cif_b: Path) -> tuple[np.ndarray, np.ndarray, list] | None:
    """Return (pts_a, pts_b_aligned, common_keys) or None on failure."""
    try:
        ca_a = _get_ca_coords(cif_a)
        ca_b = _get_ca_coords(cif_b)
        common = sorted(set(ca_a.keys()) & set(ca_b.keys()))
        if not common:
            return None
        pts_a = np.stack([ca_a[k] for k in common])
        pts_b = np.stack([ca_b[k] for k in common])
        pts_b_aligned = _kabsch_align(pts_a, pts_b)
        return pts_a, pts_b_aligned, common
    except Exception:
        return None


# ─── Cα RMSD ────────────────────────────────────────────────────────────────

def ca_rmsd(cif_a: Path, cif_b: Path) -> float | None:
    """Compute Cα RMSD (Å) between two CIF structures with Kabsch superposition.

    AF3/OF3 outputs structures in arbitrary global frames (diffusion from
    random noise). Raw Cartesian distance without alignment is meaningless
    because even a pure translation would inflate RMSD.  Kabsch superposition
    removes the optimal rigid-body rotation + translation before measuring.
    """
    result = _common_ca(cif_a, cif_b)
    if result is None:
        return None
    pts_a, pts_b_aligned, _ = result
    diff = pts_a - pts_b_aligned
    return float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))


# ─── TM-score ───────────────────────────────────────────────────────────────

def tm_score(
    cif_pred: Path,
    cif_native: Path,
    d0_start: int | None = None,
    d0_end: int | None = None,
) -> float | None:
    """Compute TM-score of *pred* against *native* (native = reference).

    TM-score ∈ [0, 1].  Scores > 0.5 generally indicate the same fold.
    Uses length-dependent scale d0(L) = 1.24 * cbrt(L - 15) - 1.8.

    Parameters
    ----------
    cif_pred : Path
        Predicted structure CIF.
    cif_native : Path
        Reference (ground-truth) structure CIF.
    d0_start, d0_end : int | None
        If provided, compute over a sub-sequence [d0_start, d0_end) for
        assessing TM-score on specific domains.  Both indices are 0-based
        into the *ordered common residue list*.  Default = full sequence.

    Returns
    -------
    float or None
        TM-score, or None if fewer than 15 common residues.
    """
    result = _common_ca(cif_pred, cif_native)
    if result is None:
        return None
    pts_native, pts_pred_aligned, _ = result

    L = pts_native.shape[0]
    if d0_start is not None or d0_end is not None:
        s = d0_start or 0
        e = d0_end or L
        pts_native = pts_native[s:e]
        pts_pred_aligned = pts_pred_aligned[s:e]
        L = pts_native.shape[0]

    if L < 15:
        return None

    # TM-score length-dependent scale  (Zhang & Skolnick, 2004)
    d0 = 1.24 * np.cbrt(L - 15) - 1.8
    d0 = max(d0, 0.5)  # floor at 0.5 for very short fragments

    di = np.sqrt(np.sum((pts_native - pts_pred_aligned) ** 2, axis=1))
    return float(np.mean(1.0 / (1.0 + (di / d0) ** 2)))


# ─── lDDT (local Distance Difference Test) ──────────────────────────────────

def _lddt_distance_matrix(coords: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Compute all-vs-all Cα distance matrix [L, L]."""
    diff = coords[:, None, :] - coords[None, :, :]          # [L, L, 3]
    dmat = np.sqrt(np.sum(diff ** 2, axis=-1))               # [L, L]
    if mask is not None:
        dmat = dmat * mask[None, :] * mask[:, None]           # zero invalid rows/cols
    return dmat


def lddt(
    cif_pred: Path,
    cif_native: Path,
    radius: float = 15.0,
    thresholds: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    sequence_separation: int = 0,
) -> dict | None:
    """lDDT (local Distance Difference Test) — Mariani et al., 2013.

    For each residue, compares all pairwise Cα distances within *radius*
    between predicted and native structures.  Reports the fraction of
    distance pairs that are preserved within each threshold.

    Parameters
    ----------
    cif_pred : Path
        Predicted structure CIF.
    cif_native : Path
        Reference (ground-truth) structure CIF.
    radius : float
        Inclusion radius in Å (default 15.0, standard CASP).
    thresholds : tuple
        Distance-preservation thresholds in Å.
    sequence_separation : int
        Minimum sequence separation between residue pairs considered.
        Default 0 = all pairs.  Set to 1 to exclude self-pairs.

    Returns
    -------
    dict or None
        {
            "global": float,            # mean lDDT over all residues
            "per_residue": np.ndarray,  # [L] lDDT per residue
            "thresholds": list[float],  # per-threshold mean
        }
    """
    result = _common_ca(cif_pred, cif_native)
    if result is None:
        return None
    pts_native, pts_pred_aligned, _ = result
    L = pts_native.shape[0]

    if L < 2:
        return None

    dmat_nat  = _lddt_distance_matrix(pts_native)
    dmat_pred = _lddt_distance_matrix(pts_pred_aligned)

    # Inclusion mask: pairs within radius in the NATIVE structure
    inclusion = (dmat_nat > 0) & (dmat_nat < radius)

    # Sequence separation filter
    if sequence_separation > 0:
        idx = np.arange(L)
        sep_mask = np.abs(idx[:, None] - idx[None, :]) >= sequence_separation
        inclusion = inclusion & sep_mask

    abs_diff = np.abs(dmat_nat - dmat_pred)  # [L, L]

    # Per-residue: average fraction over all thresholds
    per_res = np.zeros(L, dtype=np.float64)
    for thr in thresholds:
        preserved = (abs_diff < thr) & inclusion            # [L, L] bool
        preserved_per_res = preserved.sum(axis=1)            # [L]
        included_per_res  = inclusion.sum(axis=1)            # [L]
        valid = included_per_res > 0
        frac = np.zeros(L, dtype=np.float64)
        frac[valid] = preserved_per_res[valid] / included_per_res[valid]
        per_res += frac
    per_res /= len(thresholds)
    per_res = per_res.astype(np.float32)

    # Per-threshold global means
    thr_means = []
    for thr in thresholds:
        preserved = (abs_diff < thr) & inclusion
        total_preserved = preserved.sum()
        total_included = inclusion.sum()
        thr_means.append(float(total_preserved / total_included) if total_included > 0 else 0.0)

    return {
        "global": float(np.mean(per_res[valid])) if valid.any() else 0.0,
        "per_residue": per_res,
        "thresholds": thr_means,
    }


# ─── GDT-TS (Global Distance Test – Total Score) ────────────────────────────

def gdt_ts(
    cif_pred: Path,
    cif_native: Path,
    cutoffs: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0),
) -> float | None:
    """GDT-TS — Zemla et al., 2003.

    For each distance cutoff, finds the maximum number of residues that can
    be superimposed within that cutoff, then averages across cutoffs.
    Uses iterative farthest-point removal for robustness.

    Parameters
    ----------
    cif_pred, cif_native : Path
    cutoffs : tuple
        Distance cutoffs in Å (default CASP standard).

    Returns
    -------
    float or None
    """
    result = _common_ca(cif_pred, cif_native)
    if result is None:
        return None
    pts_native, pts_pred_aligned, _ = result
    L = pts_native.shape[0]

    if L < 1:
        return None

    scores = []
    for cutoff in cutoffs:
        # Iterative superposition: find max residues within cutoff
        # Standard GDT algorithm: iteratively remove farthest residue,
        # re-superpose, until all remaining within cutoff
        P = pts_native.copy()
        Q = pts_pred_aligned.copy()
        n_res = L

        while n_res > 0:
            Q_aligned = _kabsch_align(P, Q)
            dists = np.sqrt(np.sum((P - Q_aligned) ** 2, axis=1))
            max_idx = np.argmax(dists)
            if dists[max_idx] <= cutoff:
                break  # all residues within cutoff
            # Remove the worst residue
            mask = np.ones(n_res, dtype=bool)
            mask[max_idx] = False
            P = P[mask]
            Q = Q[mask]
            n_res -= 1

        scores.append(n_res)

    return float(np.mean(scores)) / L


# ─── main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="CASP16 ablation study")
    parser.add_argument(
        "--max-targets", type=int, default=5,
        help="Max number of CASP16 targets to include (shortest first). Default=5",
    )
    parser.add_argument(
        "--out-dir", type=str,
        default=str(SCRIPT_DIR / "casp16_ablation"),
        help="Root output directory",
    )
    parser.add_argument(
        "--min-len", type=int, default=513,
        help="Minimum sequence length for target selection (default=513)",
    )
    parser.add_argument(
        "--target", type=str, default=None,
        help="Run only a specific target ID (skip auto-selection)",
    )
    parser.add_argument(
        "--targets", type=str, default=None,
        help="Comma-separated list of specific target IDs to run (e.g. T0271s6,T0272s6,T0240)",
    )
    parser.add_argument(
        "--configs", type=str, default=None,
        help="Comma-separated list of config names to run (e.g. baseline,cueq_graph_fp8). Default=all.",
    )
    parser.add_argument(
        "--diverse", type=int, default=0,
        help="Select N targets from diverse length buckets. N=3 picks one each from [500-800), [800-1200), [1200-1800). Uses fixed random seed per bucket.",
    )
    parser.add_argument(
        "--no-msa", action="store_true",
        help="Reuse cached MSAs (do not clear /tmp/of3-of-ubuntu/). First run must have cached MSAs.",
    )
    args = parser.parse_args()

    # ── Filter configs if --configs specified ────────────────────────────
    global CONFIGS
    if args.configs:
        requested = set(args.configs.split(","))
        CONFIGS = [c for c in CONFIGS if c["name"] in requested]
        if not CONFIGS:
            print(f"[ERROR] No configs match --configs {args.configs}")
            print(f"  Available: {[c['name'] for c in [
                {'name':'baseline'},{'name':'fa4_only'},{'name':'sad_hodlr'},
                {'name':'sad_hodlr_fa4'},{'name':'cueq_graph_fp8'}]]}")
            sys.exit(1)
        print(f"  Configs filtered: {[c['name'] for c in CONFIGS]}")

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    query_dir = out_root / "queries"
    query_dir.mkdir(exist_ok=True)

    # ── 1. Select targets ────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  CASP16 Ablation Study")
    print("=" * 70)
    print(f"\n[1/4] Scanning CASP16 regular targets (len >= {args.min_len})...")

    all_targets = get_casp16_targets(min_len=args.min_len)
    print(f"  Found {len(all_targets)} targets with length >= {args.min_len}")

    if args.diverse > 0:
        # Bucket targets by length for diverse sampling
        buckets = [
            ("500-800",    500,  800),
            ("800-1200",    800, 1200),
            ("1200-1800",  1200, 1800),
        ]
        selected = []
        for i in range(min(args.diverse, len(buckets))):
            label, lo, hi = buckets[i]
            pool = [t for t in all_targets if lo <= t["length"] < hi]
            if not pool:
                print(f"  [warn] No targets in bucket {label}")
                continue
            rng = np.random.RandomState(42 + i)
            pick = pool[rng.randint(0, len(pool))]
            pick["bucket"] = label
            selected.append(pick)
            print(f"  Bucket {label}: {len(pool)} candidates → picked {pick['id']} ({pick['length']} res)")
    elif args.targets:
        ids = [x.strip() for x in args.targets.split(",") if x.strip()]
        selected = [t for t in all_targets if t["id"] in ids]
        # Maintain the order specified by --targets
        order = {tid: i for i, tid in enumerate(ids)}
        selected = sorted(selected, key=lambda t: order.get(t["id"], 999))
        missing = set(ids) - {t["id"] for t in selected}
        if missing:
            print(f"  [warn] Targets not found or too short: {missing}")
    elif args.target:
        selected = [t for t in all_targets if t["id"] == args.target]
        if not selected:
            print(f"  [ERROR] Target '{args.target}' not found or len < {args.min_len}")
            sys.exit(1)
    else:
        selected = all_targets[: args.max_targets]

    print(f"  Selected {len(selected)} targets:")
    for t in selected:
        print(f"    {t['id']:20s}  {t['length']:5d} residues")

    # ── 2. Build query JSONs ─────────────────────────────────────────────────
    print("\n[2/4] Creating query JSON files...")
    for t in selected:
        qpath = query_dir / f"{t['id']}.json"
        make_query_json(t["id"], t["seq"], qpath)
        t["query_json"] = qpath
        print(f"  {t['id']:20s} → {qpath}")

    # ── 3. Run inference ─────────────────────────────────────────────────────
    print(f"\n[3/4] Running inference (4 configs × {len(selected)} targets)...")
    print("  MSA is fetched fresh per target, then reused across the 4 configs.\n")

    results: dict[str, dict] = {}   # target_id → {config_name → {plddt, cif_path}}

    for t in selected:
        tid = t["id"]
        results[tid] = {}
        print(f"\n  ── Target: {tid} ({t['length']} residues) ──")

        # Clear MSA cache before the FIRST config (unless --no-msa)
        if not args.no_msa:
            subprocess.run(["rm", "-rf", "/tmp/of3-of-ubuntu/"], check=False)
        use_msa = not args.no_msa

        first_config = True
        for cfg in CONFIGS:
            cfg_name = cfg["name"]
            results_dir = out_root / f"results_{cfg_name}"
            results_dir.mkdir(parents=True, exist_ok=True)

            # Skip if already done (CIF exists from a previous run)
            existing_cif = find_sample1_cif(results_dir, tid)
            if existing_cif and existing_cif.exists():
                print(f"    ✓ {cfg['label']} — already done, skipping")
                conf_json = find_confidences_json(results_dir, tid)
                results[tid][cfg_name] = {
                    "cif": existing_cif,
                    "plddt": mean_plddt(conf_json) if conf_json else None,
                    "done": True,
                }
                first_config = False
                continue

            success = run_config(
                query_json=t["query_json"],
                config=cfg,
                out_dir=results_dir,
                msa_server=use_msa,
            )

            cif_path  = find_sample1_cif(results_dir, tid)
            conf_json = find_confidences_json(results_dir, tid)
            plddt     = mean_plddt(conf_json) if conf_json else None

            # Read PairFormer CUDA timing if available
            pf_time_s = None
            pf_trunk_s = None
            pf_head_s = None
            pf_trunk_first_s = None
            pf_trunk_replay_s = None
            pf_json = results_dir / "pairformer_timing.json"
            if pf_json.exists():
                try:
                    with open(pf_json) as f:
                        pf_data = json.load(f)
                    pf_time_s = pf_data.get("pairformer_cuda_time_s")
                    scopes = pf_data.get("pairformer_scopes", {})
                    trunk = scopes.get("trunk", {})
                    head = scopes.get("head", {})
                    pf_trunk_s = trunk.get("total_s")
                    pf_head_s = head.get("total_s")
                    pf_trunk_first_s = trunk.get("first_call_s")
                    pf_trunk_replay_s = trunk.get("replay_avg_s")
                except Exception:
                    pass

            results[tid][cfg_name] = {
                "cif": cif_path,
                "plddt": plddt,
                "pf_cuda_s": pf_time_s,
                "pf_trunk_s": pf_trunk_s,
                "pf_head_s": pf_head_s,
                "pf_trunk_first_s": pf_trunk_first_s,
                "pf_trunk_replay_s": pf_trunk_replay_s,
                "done": success,
            }

            pf_parts = []
            if pf_time_s is not None:
                pf_parts.append(f"PF={pf_time_s:.1f}s")
            if pf_trunk_s is not None:
                pf_parts.append(f"trunk={pf_trunk_s:.1f}s")
            if pf_head_s is not None:
                pf_parts.append(f"head={pf_head_s:.1f}s")
            if pf_trunk_replay_s is not None:
                pf_parts.append(f"trunk_replay={pf_trunk_replay_s:.1f}s")
            pf_str = "  " + "  ".join(pf_parts) if pf_parts else ""
            pstr = f"pLDDT={plddt:.2f}" if plddt is not None else "pLDDT=N/A"
            print(f"    {'✓' if success else '✗'} {cfg['label']} — {pstr}{pf_str}")
            first_config = False

    # ── 4. Compute structural metrics vs baseline ────────────────────────────
    print("\n[4/4] Computing structural metrics vs Baseline...")
    print(f"  {'Target':<18} {'Config':<14} {'RMSD':>8} {'TM':>7} {'lDDT':>7} {'GDT-TS':>7}")
    print("  " + "-" * 70)

    for t in selected:
        tid = t["id"]
        baseline_cif = results[tid].get("baseline", {}).get("cif")
        if not baseline_cif or not Path(str(baseline_cif)).exists():
            print(f"  {tid}: No baseline CIF — skipping metrics")
            continue
        baseline_path = Path(str(baseline_cif))
        for cfg in CONFIGS[1:]:
            cfg_name = cfg["name"]
            cfg_cif = results[tid].get(cfg_name, {}).get("cif")
            if cfg_cif and Path(str(cfg_cif)).exists():
                cfg_path = Path(str(cfg_cif))

                # Cα RMSD
                rmsd = ca_rmsd(baseline_path, cfg_path)
                results[tid][cfg_name]["rmsd_vs_baseline"] = rmsd

                # TM-score  (pred=config, native=baseline)
                tm = tm_score(cfg_path, baseline_path)
                results[tid][cfg_name]["tm_vs_baseline"] = tm

                # lDDT (global + per-residue)
                lddt_result = lddt(cfg_path, baseline_path)
                results[tid][cfg_name]["lddt_vs_baseline"] = (
                    lddt_result["global"] if lddt_result else None
                )
                results[tid][cfg_name]["lddt_per_residue"] = (
                    lddt_result["per_residue"].tolist() if lddt_result else None
                )
                results[tid][cfg_name]["lddt_by_threshold"] = (
                    lddt_result["thresholds"] if lddt_result else None
                )

                # GDT-TS
                gdt = gdt_ts(cfg_path, baseline_path)
                results[tid][cfg_name]["gdt_ts_vs_baseline"] = gdt

                # Pretty-print per-target
                r_str = f"{rmsd:>8.3f}" if rmsd is not None else "     N/A"
                t_str = f"{tm:>7.4f}" if tm is not None else "    N/A"
                l_str = f"{lddt_result['global']:>7.4f}" if lddt_result else "    N/A"
                g_str = f"{gdt:>7.4f}" if gdt is not None else "    N/A"
                print(f"  {tid:<18} {cfg_name:<14} {r_str} {t_str} {l_str} {g_str}")
            else:
                results[tid][cfg_name]["rmsd_vs_baseline"] = None
                results[tid][cfg_name]["tm_vs_baseline"] = None
                results[tid][cfg_name]["lddt_vs_baseline"] = None
                results[tid][cfg_name]["gdt_ts_vs_baseline"] = None

    # ── 5. Print & save summary ──────────────────────────────────────────────
    print("\n" + "=" * 120)
    print("  CASP16 ABLATION RESULTS")
    print("=" * 120)
    print("\n  Configurations:")
    for i, cfg in enumerate(CONFIGS, 1):
        print(f"    [{i}] {cfg['label']}")

    # ── Table A: pLDDT + RMSD (per config, per target) ───────────────────────
    print(f"\n  ── Table A: pLDDT & Cα RMSD ──")
    print(f"  {'Target':<18} {'Len':>5}", end="")
    for cfg in CONFIGS:
        print(f"  {'pLDDT':>8}  {'RMSD':>8}", end="")
    print()
    print("  " + "-" * 18 + "-" * 6 + ("  " + "-" * 8 + "  " + "-" * 8) * len(CONFIGS))

    summary_rows = []
    for t in selected:
        tid = t["id"]
        row_data = {"target": tid, "length": t["length"]}
        print(f"  {tid:<18} {t['length']:>5}", end="")
        for cfg in CONFIGS:
            cfg_name = cfg["name"]
            r = results[tid].get(cfg_name, {})
            plddt = r.get("plddt")
            rmsd  = r.get("rmsd_vs_baseline")
            pstr  = f"{plddt:>8.2f}" if plddt is not None else "     N/A"
            if cfg_name == "baseline":
                rstr = "     ref"
            else:
                rstr = f"{rmsd:>8.3f}" if rmsd is not None else "     N/A"
            print(f"  {pstr}  {rstr}", end="")
            row_data[f"{cfg_name}_plddt"] = plddt
            row_data[f"{cfg_name}_rmsd"]  = rmsd
        print()
        summary_rows.append(row_data)

    # Averages — Table A
    print("  " + "-" * 18 + "-" * 6 + ("  " + "-" * 8 + "  " + "-" * 8) * len(CONFIGS))
    print(f"  {'AVERAGE':<18} {'':>5}", end="")
    for cfg in CONFIGS:
        plddts = [r[f"{cfg['name']}_plddt"] for r in summary_rows
                  if r.get(f"{cfg['name']}_plddt") is not None]
        rmsds  = [r[f"{cfg['name']}_rmsd"]  for r in summary_rows
                  if r.get(f"{cfg['name']}_rmsd")  is not None]
        pstr = f"{np.mean(plddts):>8.2f}" if plddts else "     N/A"
        rstr = f"{np.mean(rmsds):>8.3f}" if rmsds else "     N/A"
        if cfg["name"] == "baseline":
            rstr = "     ref"
        print(f"  {pstr}  {rstr}", end="")
    print()

    # ── Table B: TM-score, lDDT, GDT-TS (non-baseline configs vs baseline) ──
    print(f"\n  ── Table B: Fold-level Metrics vs Baseline ──")
    non_baseline = [cfg for cfg in CONFIGS if cfg["name"] != "baseline"]
    print(f"  {'Target':<18} {'Len':>5}", end="")
    for cfg in non_baseline:
        print(f"  {'TM-sc':>7} {'lDDT':>7} {'GDT':>7}", end="")
    print()
    print("  " + "-" * 18 + "-" * 6 + ("  " + "-" * 7 + "  " + "-" * 7 + "  " + "-" * 7) * len(non_baseline))

    for t in selected:
        tid = t["id"]
        print(f"  {tid:<18} {t['length']:>5}", end="")
        for cfg in non_baseline:
            cfg_name = cfg["name"]
            r = results[tid].get(cfg_name, {})
            tm   = r.get("tm_vs_baseline")
            ldt  = r.get("lddt_vs_baseline")
            gdt  = r.get("gdt_ts_vs_baseline")
            t_str = f"{tm:>7.4f}" if tm is not None else "    N/A"
            l_str = f"{ldt:>7.4f}" if ldt is not None else "    N/A"
            g_str = f"{gdt:>7.4f}" if gdt is not None else "    N/A"
            print(f"  {t_str} {l_str} {g_str}", end="")
            row_data = next(r2 for r2 in summary_rows if r2["target"] == tid)
            row_data[f"{cfg_name}_tm"]   = tm
            row_data[f"{cfg_name}_lddt"] = ldt
            row_data[f"{cfg_name}_gdt"]  = gdt
        print()

    # Averages — Table B
    print("  " + "-" * 18 + "-" * 6 + ("  " + "-" * 7 + "  " + "-" * 7 + "  " + "-" * 7) * len(non_baseline))
    print(f"  {'AVERAGE':<18} {'':>5}", end="")
    for cfg in non_baseline:
        cfg_name = cfg["name"]
        tms  = [r2.get(f"{cfg_name}_tm")   for r2 in summary_rows if r2.get(f"{cfg_name}_tm")   is not None]
        ldts = [r2.get(f"{cfg_name}_lddt") for r2 in summary_rows if r2.get(f"{cfg_name}_lddt") is not None]
        gdts = [r2.get(f"{cfg_name}_gdt")  for r2 in summary_rows if r2.get(f"{cfg_name}_gdt")  is not None]
        t_str = f"{np.mean(tms):>7.4f}" if tms else "    N/A"
        l_str = f"{np.mean(ldts):>7.4f}" if ldts else "    N/A"
        g_str = f"{np.mean(gdts):>7.4f}" if gdts else "    N/A"
        print(f"  {t_str} {l_str} {g_str}", end="")
    print()

    print("\n" + "=" * 120)
    print("  RMSD   = Cα RMSD (Å) vs Baseline — lower = closer to exact computation")
    print("  TM-sc  = TM-score vs Baseline — >0.5 = same fold")
    print("  lDDT   = local Distance Difference Test vs Baseline — 1.0 = identical local geometry")
    print("  GDT-TS = Global Distance Test Total Score vs Baseline — 1.0 = identical")
    print("  pLDDT  = mean per-residue pLDDT 0–100 (higher = more confident)")
    print("=" * 120)

    # Save results JSON
    results_file = out_root / "ablation_results.json"
    serializable = {}
    for tid, configs in results.items():
        serializable[tid] = {}
        for cname, d in configs.items():
            serializable[tid][cname] = {
                k: str(v) if isinstance(v, Path) else v
                for k, v in d.items()
            }
    with open(results_file, "w") as f:
        json.dump({"summary": summary_rows, "details": serializable}, f, indent=2)
    print(f"\n  Full results saved to: {results_file}")


if __name__ == "__main__":
    main()
