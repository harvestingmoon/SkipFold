#!/usr/bin/env python3
"""
sweep_block_skip.py — Single-iteration block-skip ablation sweep.

Runs two independent sweeps per target:
  A. FORWARD skip: skip the FIRST k blocks in iteration 1 (warm-start logic).
  B. INVERTED skip: skip the LAST  k blocks in iteration 1 (negative control).

Each sweep covers k ∈ {0, 4, 8, ... , 48}.

Reference points (per target):
  - ref_1iter:  num_recycles=0 (single iteration, no recycling).
  - ref_2iter:  num_recycles=1, warmstart=(0,0) (full 2 iterations).

TM-scores are computed against the native PDB for each target.

Single-target usage (default: T0271s6):
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate kernel
    cd /home/ubuntu/openfold-3/openfoldkernels
    python3 tests/sweep_block_skip.py

Multi-target usage:
    python3 tests/sweep_block_skip.py --targets S16,S24,M14,S02,M05,M01

Skip already-completed targets:
    python3 tests/sweep_block_skip.py --targets S16,S24,M14,S02,M05,M01 --skip-targets T0271s6
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    def tqdm(iterable, **kwargs):
        return iterable

# Configuration
REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_BASE = REPO_ROOT / "sweep_outputs"
QUERIES_DIR = REPO_ROOT / "casp16_dataset" / "queries"
CKPT_PATH = os.path.expanduser("~/.openfold3/of3-p2-155k.pt")

# Default / backward-compatible single-target config
DEFAULT_TARGET = "T0271s6"
LEGACY_TARGET_JSON = REPO_ROOT / "casp16_ablation" / "queries" / "T0271s6.json"
LEGACY_RESULTS_JSON = REPO_ROOT / "tests" / "sweep_block_skip.json"

# Skip values to sweep (denser near the expected phase transition at ~36-44)
SKIP_VALUES = [0, 4, 8, 12, 16, 20, 24, 28, 32, 34, 36, 38, 40, 42, 44, 46, 48]

# Target ID → file mapping

def _target_stem(casp16_id: str) -> str:
    """Return the filename stem for a CASP16 target ID.

    CASP16 CSV IDs (S16, M05, L01, ...) map directly to query JSON filenames
    (S16.json, M05.json, ...).  No zero-padding is applied.
    T0271s6 is returned as-is (special legacy target).
    """
    return casp16_id


def target_query_json(target_id: str) -> Path:
    """Resolve the query JSON path for a CASP16 target."""
    if target_id == "T0271s6":
        return LEGACY_TARGET_JSON
    stem = _target_stem(target_id)
    return QUERIES_DIR / f"{stem}.json"


def target_native_pdb(target_id: str) -> Path | None:
    """Placeholder — CASP16 native PDBs are not in the standard dataset dir.
    TM-score will be computed against the ref_2iter prediction instead."""
    return None


# Helpers

AA3TO1 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
}


def parse_cif_ca(cif_path: str):
    """Extract C-alpha coordinates and 1-letter sequence from mmCIF."""
    coords, seq = [], []
    in_atom, col_idx = False, {}
    with open(cif_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('_atom_site.'):
                in_atom = True
                col_idx[line.split('.')[1]] = len(col_idx)
                continue
            if in_atom and line.startswith('_') and not line.startswith('_atom_site'):
                break
            if in_atom and line and not line.startswith('_'):
                p = line.split()
                if 'Cartn_x' in col_idx and len(p) > max(
                    col_idx['Cartn_x'], col_idx['Cartn_y'], col_idx['Cartn_z']
                ):
                    ai = col_idx.get('label_atom_id', -1)
                    if ai >= 0 and p[ai] == 'CA':
                        coords.append([
                            float(p[col_idx['Cartn_x']]),
                            float(p[col_idx['Cartn_y']]),
                            float(p[col_idx['Cartn_z']]),
                        ])
                        ri = col_idx.get('label_comp_id', 1)
                        seq.append(AA3TO1.get(p[ri], 'X') if ri < len(p) else 'X')
    return np.array(coords, dtype=np.float64), ''.join(seq)


def parse_pdb_ca(pdb_path: str):
    """Extract C-alpha coordinates and 1-letter sequence from PDB format."""
    coords, seq = [], []
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM") or line.startswith("HETATM"):
                atom_name = line[12:16].strip()
                if atom_name == "CA":
                    # PDB column spec (1-indexed): x=31-38, y=39-46, z=47-54
                    try:
                        x = float(line[30:38].strip())
                        y = float(line[38:46].strip())
                        z = float(line[46:54].strip())
                    except ValueError:
                        continue
                    res_name = line[17:20].strip()
                    coords.append([x, y, z])
                    seq.append(AA3TO1.get(res_name, 'X'))
    return np.array(coords, dtype=np.float64), ''.join(seq)


def parse_structure_ca(path: str):
    """Auto-detect format (CIF or PDB) and extract C-alpha coordinates."""
    path_lower = path.lower()
    if path_lower.endswith(".cif") or path_lower.endswith(".mmcif"):
        return parse_cif_ca(path)
    elif path_lower.endswith(".pdb") or path_lower.endswith(".ent"):
        return parse_pdb_ca(path)
    else:
        # Try CIF first, fall back to PDB
        try:
            return parse_cif_ca(path)
        except Exception:
            return parse_pdb_ca(path)


def compute_tm_score(pred_path: str, ref_path: str) -> float:
    """Compute TM-score between predicted and reference structure."""
    from tmtools import tm_align
    pc, ps = parse_structure_ca(pred_path)
    rc, rs = parse_structure_ca(ref_path)
    if len(pc) != len(rc) or len(pc) == 0:
        return float('nan')
    r = tm_align(pc, rc, ps, rs)
    return float(r.tm_norm_chain2)


def find_pred_structure(output_dir: Path) -> str | None:
    """Find the first predicted structure file in output directory."""
    for ext in [".cif", ".pdb"]:
        matches = list(output_dir.rglob(f"*sample_1*{ext}"))
        if matches:
            return str(matches[0])
    return None


def find_ref_structure(target_id: str) -> str | None:
    """Find the reference structure for TM-score computation.

    For all targets (including T0271s6): uses the ref_2iter prediction
    (full 2-iteration run, no skip) as the reference.  This measures
    fidelity relative to the full model rather than absolute TM-score.
    """
    ref_dir = OUTPUT_BASE / target_id / "ref_2iter_noskip"
    if ref_dir.exists():
        return find_pred_structure(ref_dir)
    return None


# Main

def _already_done(output_dir: Path) -> bool:
    """Check if a config already ran successfully (has predicted structure + timing)."""
    timing_json = output_dir / "pairformer_timing.json"
    if not timing_json.exists():
        return False
    pred = find_pred_structure(output_dir)
    return pred is not None


def _sweep_one_target(target_id: str, forward_only: bool = False) -> list[dict]:
    """Run the full forward+inverted sweep for a single target.

    If forward_only=True, the inverted (negative-control) sweep is skipped.
    Returns a list of result dicts (same format as the old main()).
    """
    query_json = target_query_json(target_id)
    if not query_json.exists():
        print(f"  ✗ Query JSON not found: {query_json}")
        return []

    target_dir = OUTPUT_BASE / target_id
    print(f"\n{'─'*70}")
    print(f"  TARGET: {target_id}  |  query: {query_json.name}")
    print(f"{'─'*70}")

    all_results = []

    # Reference points
    refs = [
        ("ref_1iter", 0, None, False, target_dir / "ref_1iter"),
        ("ref_2iter", 1, "0,0", False, target_dir / "ref_2iter_noskip"),
    ]
    for label, nr, schedule, invert, out_dir in refs:
        if _already_done(out_dir):
            print(f"  [{label}] ✓ cached")
            all_results.append({
                "label": label, "num_recycles": nr,
                "warmstart_schedule": schedule, "invert_skip": invert,
                "skip_value": 0, "target": target_id,
                "output_dir": str(out_dir), "success": True,
                "pairformer_time_ms": None, "effective_blocks": None,
                "_cached": True,
            })
        else:
            r = run_single_config_target(label, nr, schedule, invert, out_dir, query_json)
            r["skip_value"] = 0
            r["target"] = target_id
            all_results.append(r)

    # Forward skip sweep
    fwd_pbar = tqdm(SKIP_VALUES, desc=f"  {target_id} forward", unit="cfg",
                    ncols=95, bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")
    for k in fwd_pbar:
        label = f"forward_skip_{k}"
        out_dir = target_dir / label
        fwd_pbar.set_postfix_str(f"k={k}")
        if _already_done(out_dir):
            fwd_pbar.write(f"  [{label}] ✓ cached")
            all_results.append({
                "label": label, "num_recycles": 1,
                "warmstart_schedule": f"0,{k}", "invert_skip": False,
                "skip_value": k, "target": target_id,
                "output_dir": str(out_dir), "success": True,
                "pairformer_time_ms": None, "effective_blocks": None,
                "_cached": True,
            })
        else:
            r = run_single_config_target(label, 1, f"0,{k}", False, out_dir, query_json)
            r["skip_value"] = k
            r["target"] = target_id
            all_results.append(r)

    # Inverted skip sweep
    if not forward_only:
        inv_pbar = tqdm(SKIP_VALUES, desc=f"  {target_id} inverted", unit="cfg",
                        ncols=95, bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")
        for k in inv_pbar:
            label = f"inverted_skip_{k}"
            out_dir = target_dir / label
            inv_pbar.set_postfix_str(f"k={k}")
            if _already_done(out_dir):
                inv_pbar.write(f"  [{label}] ✓ cached")
                all_results.append({
                    "label": label, "num_recycles": 1,
                    "warmstart_schedule": f"0,{k}", "invert_skip": True,
                    "skip_value": k, "target": target_id,
                    "output_dir": str(out_dir), "success": True,
                    "pairformer_time_ms": None, "effective_blocks": None,
                    "_cached": True,
                })
            else:
                r = run_single_config_target(label, 1, f"0,{k}", True, out_dir, query_json)
                r["skip_value"] = k
                r["target"] = target_id
                all_results.append(r)
    else:
        print(f"  (inverted sweep skipped — forward-only mode)")

    # Compute TM-scores
    ref_structure = find_ref_structure(target_id)
    if ref_structure:
        print(f"  Reference: {Path(ref_structure).name}")
        tm_pbar = tqdm(all_results, desc=f"  {target_id} TM-score", unit="cfg",
                       ncols=85, bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")
        for r in tm_pbar:
            tm_pbar.set_postfix_str(r["label"])
            if not r.get("success"):
                r["tm_score"] = None
                continue
            if r.get("_cached"):
                timing_json = Path(r["output_dir"]) / "pairformer_timing.json"
                if timing_json.exists():
                    with open(timing_json) as f:
                        data = json.load(f)
                    r["pairformer_time_ms"] = float(data.get("pairformer_cuda_time_ms", 0))
                conv_json = Path(r["output_dir"]) / "convergence_norms.json"
                if conv_json.exists():
                    with open(conv_json) as f:
                        norms = json.load(f)
                    r["effective_blocks"] = len(norms)
            pred_path = find_pred_structure(Path(r["output_dir"]))
            if pred_path is None:
                tm_pbar.write(f"  [{r['label']}] No structure found")
                r["tm_score"] = None
                continue
            tm = compute_tm_score(pred_path, ref_structure)
            r["tm_score"] = tm
            r["pred_structure"] = pred_path
            tm_pbar.write(f"  [{r['label']}] TM={tm:.4f}")
    else:
        print(f"  WARNING: No reference structure for {target_id}, TM-scores skipped.")
        for r in all_results:
            r["tm_score"] = None

    return all_results


def run_single_config_target(
    label: str,
    num_recycles: int,
    warmstart_schedule: str | None,
    invert_skip: bool,
    output_dir: Path,
    query_json: Path,
) -> dict:
    """Like run_single_config but accepts an explicit query_json path."""
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OF3_USE_FA4"] = "true"
    env["OF3_USE_CUEQ"] = "true"
    env["OF3_USE_GRAPH_BUCKETS"] = "false"
    env["OF3_PRECISION"] = "bf16-mixed"
    env["OF3_MSA_SERVER"] = "false"
    env["OF3_OUTPUT"] = str(output_dir)
    env["OF3_NUM_RECYCLES"] = str(num_recycles)

    if warmstart_schedule is not None:
        env["OF3_USE_WARMSTART_RECYCLE"] = "true"
        env["OF3_WARMSTART_SCHEDULE"] = warmstart_schedule
        env["OF3_INVERT_SKIP"] = "true" if invert_skip else "false"
    else:
        env["OF3_USE_WARMSTART_RECYCLE"] = "false"
        env["OF3_INVERT_SKIP"] = "false"

    launcher = str(REPO_ROOT / "run_openfold_kernels.sh")

    t0 = time.time()
    result = subprocess.run(
        ["bash", launcher, str(query_json)],
        env=env,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=1800,
    )
    elapsed = time.time() - t0

    timing_ms = None
    combined = result.stdout + "\n" + result.stderr
    for line in combined.split("\n"):
        if "PairFormer GPU time:" in line:
            m = re.search(r"total=([\d.]+)\s*ms", line)
            if m:
                timing_ms = float(m.group(1))
            break

    effective_blocks = None
    for line in combined.split("\n"):
        if "effective total:" in line:
            m = re.search(r"effective total:\s*(\d+)\s*blocks", line)
            if m:
                effective_blocks = int(m.group(1))
            break

    if timing_ms is None:
        timing_json = output_dir / "pairformer_timing.json"
        if timing_json.exists():
            with open(timing_json) as f:
                data = json.load(f)
            timing_ms = float(data.get("pairformer_cuda_time_ms", 0))

    success = (timing_ms is not None and timing_ms > 0)

    print(f"  [{label}] {'OK' if success else 'FAIL'} — "
          f"{timing_ms:.1f} ms, {effective_blocks} eff.blocks, "
          f"{elapsed:.1f}s wall")

    return {
        "label": label,
        "num_recycles": num_recycles,
        "warmstart_schedule": warmstart_schedule,
        "invert_skip": invert_skip,
        "pairformer_time_ms": timing_ms,
        "effective_blocks": effective_blocks,
        "wall_time_s": elapsed,
        "success": success,
        "output_dir": str(output_dir),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Block-skip ablation sweep — single or multi-target")
    parser.add_argument(
        "--targets", type=str, default=None,
        help="Comma-separated CASP16 target IDs, e.g. S16,S24,M14,S02,M05,M01")
    parser.add_argument(
        "--skip-targets", type=str, default=None,
        help="Comma-separated target IDs to skip (already completed), e.g. T0271s6")
    parser.add_argument(
        "--forward-only", action="store_true", default=False,
        help="Skip inverted (negative-control) sweep — halves runtime per target")
    args = parser.parse_args()

    # Resolve target list
    if args.targets:
        targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    else:
        targets = [DEFAULT_TARGET]  # backward-compatible: T0271s6 only

    skip_set = set()
    if args.skip_targets:
        skip_set = {t.strip() for t in args.skip_targets.split(",") if t.strip()}

    targets_to_run = [t for t in targets if t not in skip_set]

    print("=" * 70)
    print("  BLOCK-SKIP ABLATION SWEEP")
    print("=" * 70)
    print(f"  Targets to run : {targets_to_run if targets_to_run else '(none)'}")
    print(f"  Targets skipped: {sorted(skip_set) if skip_set else '(none)'}")
    print(f"  Skip values    : {SKIP_VALUES}")
    n_inv = len(SKIP_VALUES) if not args.forward_only else 0
    print(f"  Configs/target : {len(SKIP_VALUES)} forward + {n_inv} inverted + 2 refs = {len(SKIP_VALUES)+n_inv+2}")
    if args.forward_only:
        print(f"  Mode           : forward-only (inverted skipped)")
    if HAS_TQDM:
        print(f"  Progress bars  : ✓ (tqdm)")
    print("=" * 70)

    if not targets_to_run:
        print("\n  All targets skipped — nothing to do.")
        return

    # Run sweep for each target
    for target_id in targets_to_run:
        results = _sweep_one_target(target_id, forward_only=args.forward_only)

        # Per-target output JSON
        if target_id == DEFAULT_TARGET:
            out_json = LEGACY_RESULTS_JSON
        else:
            out_json = REPO_ROOT / "tests" / f"sweep_{target_id}.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)

        ok = sum(1 for r in results if r.get("success"))
        with_tm = sum(1 for r in results if r.get("tm_score") is not None)
        print(f"\n  ✓ {target_id}: {ok}/{len(results)} successful, {with_tm} with TM-score")
        print(f"    saved → {out_json}")

    print(f"\n{'='*70}")
    print(f"  All targets complete.")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
