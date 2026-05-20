#!/usr/bin/env python3
"""
sweep_block_skip.py — Single-iteration block-skip ablation sweep on T0271s6.

Runs two independent sweeps:
  A. FORWARD skip: skip the FIRST k blocks in iteration 1 (warm-start logic).
  B. INVERTED skip: skip the LAST  k blocks in iteration 1 (negative control).

Each sweep covers k ∈ {0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 38, 40, 42, 44, 46, 48}.

Reference points:
  - ref_1iter:  num_recycles=0 (single iteration, no recycling, 56 blocks).
  - ref_2iter:  num_recycles=1, warmstart=(0,0) (full 2 iterations, 108 blocks).

Output: tests/sweep_block_skip.json

Usage:
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate kernel
    cd /home/ubuntu/openfold-3/openfoldkernels
    python3 tests/sweep_block_skip.py
"""

from __future__ import annotations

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

# ── Configuration ──────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_BASE = REPO_ROOT / "sweep_outputs"
RESULTS_JSON = REPO_ROOT / "tests" / "sweep_block_skip.json"
TARGET_JSON = REPO_ROOT / "casp16_ablation" / "queries" / "T0271s6.json"
CKPT_PATH = os.path.expanduser("~/.openfold3/of3-p2-155k.pt")

# Skip values to sweep (denser near the expected phase transition at ~36-44)
SKIP_VALUES = [0, 4, 8, 12, 16, 20, 24, 28, 32, 34, 36, 38, 40, 42, 44, 46, 48]

# ── Helpers ────────────────────────────────────────────────────────────────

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


def compute_tm_score(pred_cif: str, ref_cif: str) -> float:
    """Compute TM-score between predicted and reference structure."""
    from tmtools import tm_align
    pc, ps = parse_cif_ca(pred_cif)
    rc, rs = parse_cif_ca(ref_cif)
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


def find_ref_structure() -> str | None:
    """Find the reference Baseline-4iter structure for TM-score computation."""
    ref_dir = REPO_ROOT / "pareto_outputs" / "T0271s6" / "Baseline-4iter"
    if ref_dir.exists():
        return find_pred_structure(ref_dir)
    return None


def run_single_config(
    label: str,
    num_recycles: int,
    warmstart_schedule: str | None,  # None = no warmstart
    invert_skip: bool,
    output_dir: Path,
) -> dict:
    """Run a single configuration and return timing + block count."""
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
        ["bash", launcher, str(TARGET_JSON)],
        env=env,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=1200,
    )
    elapsed = time.time() - t0

    # Parse PairFormer GPU time from output
    timing_ms = None
    combined = result.stdout + "\n" + result.stderr
    for line in combined.split("\n"):
        if "PairFormer GPU time:" in line:
            m = re.search(r"total=([\d.]+)\s*ms", line)
            if m:
                timing_ms = float(m.group(1))
            break

    # Parse effective block count from warmstart log
    effective_blocks = None
    for line in combined.split("\n"):
        if "effective total:" in line:
            m = re.search(r"effective total:\s*(\d+)\s*blocks", line)
            if m:
                effective_blocks = int(m.group(1))
            break

    # Fallback: read timing from pairformer_timing.json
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


def compute_skip_value(schedule_str: str) -> int:
    """Extract the skip value for iteration 1 from a schedule string like '0,24'."""
    parts = [int(x.strip()) for x in schedule_str.split(",")]
    if len(parts) >= 2:
        return parts[1]
    return 0


# ── Main ───────────────────────────────────────────────────────────────────

def _already_done(output_dir: Path) -> bool:
    """Check if a config already ran successfully (has predicted structure + timing)."""
    timing_json = output_dir / "pairformer_timing.json"
    if not timing_json.exists():
        return False
    pred = find_pred_structure(output_dir)
    return pred is not None


def main():
    print("=" * 70)
    print("  BLOCK-SKIP ABLATION SWEEP — T0271s6")
    print("=" * 70)
    print(f"  Forward skip values: {SKIP_VALUES}")
    print(f"  Inverted skip values: {SKIP_VALUES}")
    print(f"  Output JSON: {RESULTS_JSON}")
    if HAS_TQDM:
        print(f"  Progress bars: ✓ (tqdm)")
    print("=" * 70)

    all_results = []

    # ── Reference: 1-iteration (no recycling) ────────────────────────────
    print("\n── Phase 1/4: Reference Points ──")
    ref_dirs = [
        ("ref_1iter", 0, None, False, OUTPUT_BASE / "T0271s6" / "ref_1iter"),
        ("ref_2iter", 1, "0,0", False, OUTPUT_BASE / "T0271s6" / "ref_2iter_noskip"),
    ]
    for label, nr, schedule, invert, out_dir in ref_dirs:
        if _already_done(out_dir):
            print(f"  [{label}] ✓ already complete, skipping")
            all_results.append({
                "label": label, "num_recycles": nr,
                "warmstart_schedule": schedule, "invert_skip": invert,
                "skip_value": 0, "target": "T0271s6",
                "output_dir": str(out_dir), "success": True,
                "pairformer_time_ms": None, "effective_blocks": None,
                "_cached": True,
            })
        else:
            r = run_single_config(label, nr, schedule, invert, out_dir)
            r["skip_value"] = 0
            r["target"] = "T0271s6"
            all_results.append(r)

    # ── Forward skip sweep ──────────────────────────────────────────────
    print("\n── Phase 2/4: Forward Skip Sweep (skip FIRST k blocks in iter 1) ──")
    fwd_pbar = tqdm(SKIP_VALUES, desc="Forward skip", unit="config",
                    ncols=90, bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")
    for k in fwd_pbar:
        label = f"forward_skip_{k}"
        out_dir = OUTPUT_BASE / "T0271s6" / label
        fwd_pbar.set_postfix_str(f"k={k}")
        if _already_done(out_dir):
            fwd_pbar.write(f"  [{label}] ✓ cached")
            all_results.append({
                "label": label, "num_recycles": 1,
                "warmstart_schedule": f"0,{k}", "invert_skip": False,
                "skip_value": k, "target": "T0271s6",
                "output_dir": str(out_dir), "success": True,
                "pairformer_time_ms": None, "effective_blocks": None,
                "_cached": True,
            })
        else:
            schedule = f"0,{k}"
            r = run_single_config(label, 1, schedule, False, out_dir)
            r["skip_value"] = k
            r["target"] = "T0271s6"
            all_results.append(r)

    # ── Inverted skip sweep ─────────────────────────────────────────────
    print("\n── Phase 3/4: Inverted Skip Sweep (skip LAST k blocks in iter 1) ──")
    inv_pbar = tqdm(SKIP_VALUES, desc="Inverted skip", unit="config",
                    ncols=90, bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")
    for k in inv_pbar:
        label = f"inverted_skip_{k}"
        out_dir = OUTPUT_BASE / "T0271s6" / label
        inv_pbar.set_postfix_str(f"k={k}")
        if _already_done(out_dir):
            inv_pbar.write(f"  [{label}] ✓ cached")
            all_results.append({
                "label": label, "num_recycles": 1,
                "warmstart_schedule": f"0,{k}", "invert_skip": True,
                "skip_value": k, "target": "T0271s6",
                "output_dir": str(out_dir), "success": True,
                "pairformer_time_ms": None, "effective_blocks": None,
                "_cached": True,
            })
        else:
            schedule = f"0,{k}"
            r = run_single_config(label, 1, schedule, True, out_dir)
            r["skip_value"] = k
            r["target"] = "T0271s6"
            all_results.append(r)

    # ── Compute TM-scores against reference ─────────────────────────────
    print("\n── Phase 4/4: Computing TM-scores ──")
    ref_structure = find_ref_structure()
    if ref_structure:
        print(f"  Reference structure: {ref_structure}")
        tm_pbar = tqdm(all_results, desc="TM-score", unit="config",
                       ncols=80, bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")
        for r in tm_pbar:
            tm_pbar.set_postfix_str(r["label"])
            if not r.get("success"):
                r["tm_score"] = None
                continue
            # Re-read timing from cached runs
            if r.get("_cached"):
                timing_json = Path(r["output_dir"]) / "pairformer_timing.json"
                if timing_json.exists():
                    with open(timing_json) as f:
                        data = json.load(f)
                    r["pairformer_time_ms"] = float(data.get("pairformer_cuda_time_ms", 0))
                # Parse effective blocks from warmstart log if available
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
            tm_pbar.write(f"  [{r['label']}] TM-score = {tm:.4f}")
    else:
        print("  WARNING: No reference structure found, TM-scores not computed.")
        for r in all_results:
            r["tm_score"] = None

    # ── Save results ────────────────────────────────────────────────────
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_JSON, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*70}")
    print(f"  Results saved to {RESULTS_JSON}")
    print(f"  Successful: {sum(1 for r in all_results if r.get('success'))}/{len(all_results)}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
