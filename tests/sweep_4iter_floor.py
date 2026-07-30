#!/usr/bin/env python3
"""
sweep_4iter_floor.py — 4-iteration block-skip floor-value ablation on T0271s6.

Runs a forward-skip sweep at num_recycles=3 (4 total iterations) with:
  - Iteration 0 always runs all 48 blocks (k0 = 0).
  - Iterations 1–3 skip the same k blocks (k ∈ FLOOR_SKIP_VALUES).

Also computes a 4-iteration reference (k = 0,0,0,0).

TM-scores are measured against the 4-iteration full baseline prediction.

Usage:
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate kernel
    cd /home/ubuntu/openfold-3/openfoldkernels
    python3 tests/sweep_4iter_floor.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# Configuration
REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_BASE = REPO_ROOT / "sweep_4iter_outputs"
QUERY_JSON = REPO_ROOT / "casp16_ablation" / "queries" / "T0271s6.json"
TARGET_ID = "T0271s6"

# Floor-value skip values (dense near the expected 36–44 transition)
FLOOR_SKIP_VALUES = [0, 4, 8, 12, 16, 20, 24, 28, 32, 34, 36, 38, 40, 42, 44]

# TM-score helpers
AA3TO1 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
}


def parse_cif_ca(cif_path: str):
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


def compute_tm_score(pred_path: str, ref_path: str) -> float:
    from tmtools import tm_align
    pc, ps = parse_cif_ca(pred_path)
    rc, rs = parse_cif_ca(ref_path)
    if len(pc) != len(rc) or len(pc) == 0:
        return float('nan')
    r = tm_align(pc, rc, ps, rs)
    return float(r.tm_norm_chain2)


def find_pred_structure(output_dir: Path) -> str | None:
    """Find first predicted CIF in output_dir (recurses into seed_*/)."""
    for ext in [".cif"]:
        matches = list(output_dir.rglob(f"*sample_1*{ext}"))
        if matches:
            return str(matches[0])
    return None


# Run helpers

def _already_done(output_dir: Path) -> bool:
    timing = output_dir / TARGET_ID / "seed_42" / "timing.json"
    if not timing.exists():
        return False
    pred = find_pred_structure(output_dir)
    return pred is not None


def run_config(label: str, schedule: str, output_dir: Path) -> dict:
    """Run one config and return result dict."""
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OF3_USE_FA4"] = "true"
    env["OF3_USE_CUEQ"] = "true"
    env["OF3_USE_GRAPH_BUCKETS"] = "false"
    env["OF3_PRECISION"] = "bf16-mixed"
    env["OF3_MSA_SERVER"] = "false"
    env["OF3_OUTPUT"] = str(output_dir)
    env["OF3_NUM_RECYCLES"] = "3"        # 4 iterations
    env["OF3_USE_WARMSTART_RECYCLE"] = "true"
    env["OF3_WARMSTART_SCHEDULE"] = schedule
    env["OF3_INVERT_SKIP"] = "false"

    launcher = str(REPO_ROOT / "run_openfold_kernels.sh")

    print(f"  [{label}] Running schedule={schedule} ...", flush=True)
    t0 = time.time()
    result = subprocess.run(
        ["bash", launcher, str(QUERY_JSON)],
        env=env,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=3600,
    )
    elapsed = time.time() - t0

    success = result.returncode == 0
    if not success:
        print(f"  [{label}] FAILED (rc={result.returncode})")
        # Print last 20 lines of stderr
        stderr_lines = result.stderr.strip().split("\n")
        for line in stderr_lines[-20:]:
            print(f"    {line}")

    timing_ms = None
    for line in (result.stdout + result.stderr).split("\n"):
        if "PairFormer" in line and "ms" in line:
            try:
                parts = line.strip().split()
                for i, p in enumerate(parts):
                    if p.replace(".", "").isdigit():
                        timing_ms = float(p)
                        break
            except ValueError:
                pass

    return {
        "label": label,
        "schedule": schedule,
        "num_recycles": 3,
        "output_dir": str(output_dir),
        "success": success,
        "pairformer_time_ms": timing_ms,
        "wall_time_s": elapsed,
    }


# Main

def main():
    if not QUERY_JSON.exists():
        print(f"ERROR: Query JSON not found: {QUERY_JSON}")
        sys.exit(1)

    target_dir = OUTPUT_BASE / TARGET_ID
    target_dir.mkdir(parents=True, exist_ok=True)

    results = []

    # 4-iteration reference (k=0,0,0,0)
    ref_label = "ref_4iter_noskip"
    ref_dir = target_dir / ref_label
    if _already_done(ref_dir):
        print(f"[{ref_label}] ✓ cached")
        results.append({
            "label": ref_label, "schedule": "0,0,0,0",
            "num_recycles": 3, "output_dir": str(ref_dir),
            "success": True, "pairformer_time_ms": None,
            "wall_time_s": None, "_cached": True,
        })
    else:
        r = run_config(ref_label, "0,0,0,0", ref_dir)
        results.append(r)

    # Forward skip sweep (same k for iterations 1–3)
    for k in FLOOR_SKIP_VALUES:
        if k == 0:
            continue  # already covered by ref
        label = f"4iter_skip_{k}"
        out_dir = target_dir / label
        schedule = f"0,{k},{k},{k}"

        if _already_done(out_dir):
            print(f"  [{label}] ✓ cached")
            results.append({
                "label": label, "schedule": schedule,
                "num_recycles": 3, "output_dir": str(out_dir),
                "success": True, "pairformer_time_ms": None,
                "wall_time_s": None, "skip_value": k,
                "_cached": True,
            })
        else:
            r = run_config(label, schedule, out_dir)
            r["skip_value"] = k
            results.append(r)

    # Compute TM-scores
    ref_structure = find_pred_structure(ref_dir)
    if ref_structure:
        print(f"\nReference structure: {Path(ref_structure).name}")
        for r in results:
            if not r.get("success"):
                r["tm_score"] = None
                continue
            if r.get("_cached"):
                timing_json = Path(r["output_dir"]) / TARGET_ID / "seed_42" / "timing.json"
                if timing_json.exists():
                    with open(timing_json) as f:
                        data = json.load(f)
                    r["pairformer_time_ms"] = float(
                        data.get("pairformer_cuda_time_ms", 0)
                    )
            pred_path = find_pred_structure(Path(r["output_dir"]))
            if pred_path is None:
                print(f"  [{r['label']}] No structure found")
                r["tm_score"] = None
                continue
            tm = compute_tm_score(pred_path, ref_structure)
            r["tm_score"] = float(tm)
            r["pred_structure"] = pred_path
            print(f"  [{r['label']}] TM={tm:.4f}")
    else:
        print("WARNING: No reference structure, TM-scores skipped.")
        for r in results:
            r["tm_score"] = None

    # Save results
    out_json = target_dir / "sweep_4iter_floor_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_json}")

    # Summary table
    print(f"\n{'='*70}")
    print(f"{'Label':<22} {'k':>4} {'TM':>8} {'Time(ms)':>10} {'Success':>8}")
    print(f"{'-'*70}")
    for r in results:
        k = r.get("skip_value", 0)
        tm = r.get("tm_score")
        tm_str = f"{tm:.4f}" if tm is not None else "N/A"
        t_ms = r.get("pairformer_time_ms")
        t_str = f"{t_ms:.0f}" if t_ms else "N/A"
        ok = "✓" if r.get("success") else "✗"
        print(f"{r['label']:<22} {k:>4} {tm_str:>8} {t_str:>10} {ok:>8}")

    # Key finding
    ref_tm = None
    floor_tms = []
    for r in results:
        if r["label"] == "ref_4iter_noskip":
            ref_tm = r.get("tm_score")
        elif r.get("skip_value") is not None and r.get("skip_value") >= 36:
            if r.get("tm_score") is not None:
                floor_tms.append((r["skip_value"], r["tm_score"]))

    if ref_tm is not None and floor_tms:
        print(f"\n{'='*70}")
        print(f"Reference TM (4-iter full): {ref_tm:.4f}")
        print(f"Floor TM values (k >= 36):")
        for k, tm in sorted(floor_tms):
            ratio = tm / ref_tm * 100
            print(f"  k={k:>2}: TM={tm:.4f}  ({ratio:.1f}% of reference)")
        best_floor = max(floor_tms, key=lambda x: x[1])
        print(f"\nBest floor: k={best_floor[0]}, TM={best_floor[1]:.4f} "
              f"({best_floor[1]/ref_tm*100:.1f}% of ref)")

    print(f"\nDone. {len(results)} configurations evaluated.")


if __name__ == "__main__":
    main()
