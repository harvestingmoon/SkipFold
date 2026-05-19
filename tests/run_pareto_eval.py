#!/usr/bin/env python3
"""
run_pareto_eval.py — Pareto Frontier Orchestrator for Warm-Start Recycling.

Evaluates baseline configurations (reducing total recycling iterations)
against Warm-Start configurations (skipping early blocks in later iterations).
Produces a structured JSON with timing and TM-score for each configuration.

Usage:
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate kernel
    cd /home/ubuntu/openfold-3/openfoldkernels
    python3 tests/run_pareto_eval.py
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

# ── Configuration ──────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_BASE = REPO_ROOT / "pareto_outputs"
RESULTS_JSON = REPO_ROOT / "tests" / "pareto_results.json"
CKPT_PATH = os.path.expanduser("~/.openfold3/of3-p2-155k.pt")

# Targets to evaluate (CASP16 queries)
TARGETS = [
    REPO_ROOT / "casp16_ablation" / "queries" / "T0271s6.json",
]

# ── Pareto Configurations ──────────────────────────────────────────────────
# (label, OF3_NUM_RECYCLES, OF3_WARMSTART_SCHEDULE)
# num_recycles = N means N+1 total iterations (recycles 0 = train, 3 = inference)
# Schedule "none" means standard execution (no block skipping)
# Warm-start configs use num_recycles=3 (4 iters) and skip blocks

PARETO_CONFIGS = [
    # ── Baseline: standard execution with fewer recycling iterations ────
    ("Baseline-4iter",  3, "none"),       # 4 iters × 48 = 192 blocks
    ("Baseline-3iter",  2, "none"),       # 3 × 48 = 144 blocks
    ("Baseline-2iter",  1, "none"),       # 2 × 48 = 96 blocks
    ("Baseline-1iter",  0, "none"),       # 1 × 48 = 48 blocks

    # ── Warm-Start (main Pareto curve) ─────────────────────────────────
    ("WS-Conservative", 3, "0,6,6,6"),    # 48+42+42+42 = 174 blocks
    ("WS-Moderate",     3, "0,12,12,12"), # 48+36+36+36 = 156 blocks
    ("WS-Aggressive",   3, "0,12,24,24"), # 48+36+24+24 = 132 blocks
    ("WS-Extreme",      3, "0,24,36,36"), # 48+24+12+12 = 96 blocks

    # ── Extreme ablation: push the frontier further ────────────────────
    ("WS-X-30-36-36",   3, "0,30,36,36"), # 48+18+12+12 = 90 blocks
    ("WS-X-36-40-40",   3, "0,36,40,40"), # 48+12+8+8   = 76 blocks
    ("WS-X-40-42-42",   3, "0,40,42,42"), # 48+8+6+6    = 68 blocks
    ("WS-X-24-30-36",   3, "0,24,30,36"), # 48+24+18+12 = 102 blocks
]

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


def parse_timing_from_dir(output_dir: Path) -> float | None:
    """Extract PairFormer total GPU time from timing JSON."""
    timing_json = output_dir / "pairformer_timing.json"
    if not timing_json.exists():
        return None
    with open(timing_json) as f:
        data = json.load(f)
    return float(data.get("pairformer_cuda_time_ms", 0))


def parse_block_count_from_dir(output_dir: Path) -> int | None:
    """Extract number of block calls from convergence norms."""
    conv_json = output_dir / "convergence_norms.json"
    if not conv_json.exists():
        return None
    with open(conv_json) as f:
        norms = json.load(f)
    return len(norms)


def find_pdb_or_cif(output_dir: Path, pattern: str = "*sample_1_model*") -> str | None:
    """Find the first predicted structure file in output directory."""
    for ext in [".cif", ".pdb"]:
        matches = list(output_dir.rglob(f"*sample_1*{ext}"))
        if matches:
            return str(matches[0])
    return None


def run_config(
    target_json: str,
    label: str,
    num_recycles: int,
    warmstart_schedule: str,
    output_dir: Path,
) -> dict:
    """Run a single Pareto configuration and return results."""
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OF3_USE_FA4"] = "true"
    env["OF3_USE_CUEQ"] = "true"
    env["OF3_USE_GRAPH_BUCKETS"] = "false"
    env["OF3_PRECISION"] = "bf16-mixed"
    env["OF3_MSA_SERVER"] = "false"
    env["OF3_OUTPUT"] = str(output_dir)
    env["OF3_NUM_RECYCLES"] = str(num_recycles)

    if warmstart_schedule != "none":
        env["OF3_USE_WARMSTART_RECYCLE"] = "true"
        env["OF3_WARMSTART_SCHEDULE"] = warmstart_schedule
    else:
        env["OF3_USE_WARMSTART_RECYCLE"] = "false"

    launcher = str(REPO_ROOT / "run_openfold_kernels.sh")

    print(f"\n{'='*70}")
    print(f"  [{label}] num_recycles={num_recycles}, warmstart={warmstart_schedule}")
    print(f"  Output → {output_dir}")
    print(f"{'='*70}")

    t0 = time.time()
    result = subprocess.run(
        ["bash", launcher, target_json],
        env=env,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=1200,
    )
    elapsed = time.time() - t0

    # Parse timing from output
    timing_ms = None
    for line in result.stdout.split("\n") + result.stderr.split("\n"):
        if "PairFormer GPU time:" in line:
            m = re.search(r"total=([\d.]+)\s*ms", line)
            if m:
                timing_ms = float(m.group(1))
            break

    if timing_ms is None:
        timing_ms = parse_timing_from_dir(output_dir)

    block_count = parse_block_count_from_dir(output_dir)
    success = (timing_ms is not None and timing_ms > 0)

    status = "OK" if success else "FAILED"
    print(f"  [{label}] {status} — {timing_ms:.1f} ms, {block_count} blocks, {elapsed:.1f}s wall")

    return {
        "label": label,
        "num_recycles": num_recycles,
        "warmstart_schedule": warmstart_schedule,
        "pairformer_time_ms": timing_ms,
        "block_count": block_count,
        "wall_time_s": elapsed,
        "success": success,
        "output_dir": str(output_dir),
    }


def compute_all_tm_scores(results: list[dict], ref_target: str) -> None:
    """Compute TM-scores for all successful runs against the reference."""
    if not ref_target:
        print("\n[skip] No reference structure for TM-score comparison.")
        return

    print(f"\n{'='*70}")
    print(f"  Computing TM-scores against reference")
    print(f"{'='*70}")

    for r in results:
        if not r.get("success"):
            r["tm_score"] = None
            continue

        pred_path = find_pdb_or_cif(Path(r["output_dir"]))
        if pred_path is None:
            print(f"  [{r['label']}] No structure found, skipping TM-score")
            r["tm_score"] = None
            continue

        tm = compute_tm_score(pred_path, ref_target)
        r["tm_score"] = tm
        r["pred_structure"] = pred_path
        print(f"  [{r['label']}] TM-score = {tm:.4f}")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  PARETO FRONTIER EVALUATOR — Warm-Start Recycling")
    print("=" * 70)
    print(f"  Targets: {len(TARGETS)}")
    print(f"  Configs: {len(PARETO_CONFIGS)}")
    print(f"  Output:  {RESULTS_JSON}")
    print("=" * 70)

    all_results = []

    for target_json in TARGETS:
        target_path = Path(target_json)
        if not target_path.exists():
            print(f"\n[skip] Target not found: {target_json}")
            continue

        target_name = target_path.stem
        target_results = []

        print(f"\n{'#'*70}")
        print(f"#  TARGET: {target_name}")
        print(f"{'#'*70}")

        for label, num_recycles, warmstart_schedule in PARETO_CONFIGS:
            run_dir = OUTPUT_BASE / target_name / label.replace(" ", "_")
            r = run_config(
                target_json=str(target_path),
                label=label,
                num_recycles=num_recycles,
                warmstart_schedule=warmstart_schedule,
                output_dir=run_dir,
            )
            r["target"] = target_name
            target_results.append(r)

        # Compute TM-scores: use the Baseline-4iter sample 1 as reference
        baseline_dir = OUTPUT_BASE / target_name / "Baseline-4iter"
        ref_structure = find_pdb_or_cif(baseline_dir)
        compute_all_tm_scores(target_results, ref_structure)

        all_results.extend(target_results)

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
