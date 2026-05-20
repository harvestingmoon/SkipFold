#!/usr/bin/env python3
"""
run_casp16_benchmark.py — SkipFold vs Baseline benchmark across CASP16 targets.

Selects 50 targets (20 Short, 20 Medium, 10 Long, 50/50 FM/TBM split),
runs baseline (FA4+CUEQ) and SkipFold (FA4+CUEQ+WarmStart 0,40,40,40),
computes TM-scores, and produces a summary CSV + console report.

Usage:
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate kernel
    cd /home/ubuntu/openfold-3/openfoldkernels
    python3 tests/run_casp16_benchmark.py

Dependencies: pandas, tqdm, numpy, tmtools (all in kernel conda env)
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
import pandas as pd
from tqdm import tqdm

# ═══════════════════════════════════════════════════════════════════════════
# Configuration — edit paths here
# ═══════════════════════════════════════════════════════════════════════════

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = REPO_ROOT / "casp16_dataset"
QUERIES_DIR = DATASET_ROOT / "queries"
NATIVES_DIR = DATASET_ROOT / "natives"
OUTPUT_DIR = REPO_ROOT / "benchmark_outputs"
RESULTS_CSV = REPO_ROOT / "tests" / "skipfold_results.csv"
DATASET_CSV = REPO_ROOT / "tests" / "casp16_dataset.csv"
CKPT_PATH = os.path.expanduser("~/.openfold3/of3-p2-155k.pt")
LAUNCHER = str(REPO_ROOT / "run_openfold_kernels.sh")

# Baseline: FA4 + CUEQ (hardware-exact kernels)
BASELINE_ENV = {
    "OF3_USE_FA4": "true",
    "OF3_USE_CUEQ": "true",
    "OF3_USE_WARMSTART_RECYCLE": "false",
    "OF3_USE_GRAPH_BUCKETS": "false",
    "OF3_PRECISION": "bf16-mixed",
    "OF3_MSA_SERVER": "false",
}

# SkipFold: FA4 + CUEQ + Warm-Start Recycling
SKIPFOLD_ENV = {
    **BASELINE_ENV,
    "OF3_USE_WARMSTART_RECYCLE": "true",
    "OF3_WARMSTART_SCHEDULE": "0,40,40,40",
}

# Length bins
SHORT_MAX = 299
MEDIUM_MAX = 800


# ═══════════════════════════════════════════════════════════════════════════
# TM-Score computation (via tmtools Python library)
# ═══════════════════════════════════════════════════════════════════════════

AA3TO1 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
}


def parse_cif_ca(cif_path: str) -> tuple[np.ndarray, str]:
    """Extract C-alpha coords and 1-letter sequence from mmCIF."""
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


def compute_tm_score(pred_cif: str, ref_path: str) -> float | None:
    """Compute TM-score between predicted and reference structure.

    Handles both .cif (from our inference) and .pdb (native) formats.
    """
    try:
        from tmtools import tm_align

        # Parse predicted CIF
        pc, ps = parse_cif_ca(pred_cif)

        # Parse reference (CIF or PDB)
        if ref_path.endswith('.cif'):
            rc, rs = parse_cif_ca(ref_path)
        elif ref_path.endswith('.pdb'):
            rc, rs = parse_pdb_ca(ref_path)
        else:
            return None

        if len(pc) == 0 or len(rc) == 0:
            return None

        # Truncate or pad to match
        min_len = min(len(pc), len(rc))
        if min_len < 10:
            return None

        r = tm_align(pc[:min_len], rc[:min_len], ps[:min_len], rs[:min_len])
        return float(r.tm_norm_chain2)
    except Exception as e:
        print(f"  [TM-score error] {e}")
        return None


def parse_pdb_ca(pdb_path: str) -> tuple[np.ndarray, str]:
    """Extract C-alpha coords and sequence from PDB format."""
    coords, seq = [], []
    AA3 = {'ALA':'A','CYS':'C','ASP':'D','GLU':'E','PHE':'F','GLY':'G','HIS':'H',
           'ILE':'I','LYS':'K','LEU':'L','MET':'M','ASN':'N','PRO':'P','GLN':'Q',
           'ARG':'R','SER':'S','THR':'T','VAL':'V','TRP':'W','TYR':'Y'}
    with open(pdb_path) as f:
        for line in f:
            if line.startswith('ATOM') and line[13:15].strip() == 'CA':
                try:
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    coords.append([x, y, z])
                    res = line[17:20].strip()
                    seq.append(AA3.get(res, 'X'))
                except (ValueError, IndexError):
                    pass
    return np.array(coords, dtype=np.float64), ''.join(seq)


# ═══════════════════════════════════════════════════════════════════════════
# Target selection & dataset creation
# ═══════════════════════════════════════════════════════════════════════════

def load_all_targets() -> pd.DataFrame:
    """Load targets from the pre-built dataset CSV."""
    if DATASET_CSV.exists():
        df = pd.read_csv(DATASET_CSV)
        # Ensure required columns exist
        for col in ['target_id', 'length', 'category', 'query_json']:
            if col not in df.columns:
                raise KeyError(f"Dataset CSV missing column: {col}")
        # Derive length_cat from length if not present
        if 'length_cat' not in df.columns:
            df['length_cat'] = df['length'].apply(
                lambda n: 'Short' if n <= SHORT_MAX else ('Medium' if n <= MEDIUM_MAX else 'Long')
            )
        print(f"  Loaded {len(df)} targets from {DATASET_CSV}")
        return df
    else:
        raise FileNotFoundError(f"Dataset CSV not found: {DATASET_CSV}. Run dataset builder first.")


def select_targets(df: pd.DataFrame,
                   n_short: int = 20,
                   n_medium: int = 20,
                   n_long: int = 10) -> pd.DataFrame:
    """Select targets ensuring 50/50 FM/TBM split within each length bin."""
    selected = []

    for length_cat, n_wanted in [('Short', n_short), ('Medium', n_medium), ('Long', n_long)]:
        pool = df[df['length_cat'] == length_cat]
        n_fm = n_wanted // 2
        n_tbm = n_wanted - n_fm

        fm_pool = pool[pool['category'] == 'FM']
        tbm_pool = pool[pool['category'] == 'TBM']

        # Take min of available and wanted
        fm_sel = fm_pool.head(n_fm)
        tbm_sel = tbm_pool.head(n_tbm)

        # If not enough in one category, fill from the other
        if len(fm_sel) < n_fm:
            extra = tbm_pool.iloc[len(tbm_sel):len(tbm_sel) + n_fm - len(fm_sel)]
            fm_sel = pd.concat([fm_sel, extra])
        if len(tbm_sel) < n_tbm:
            extra = fm_pool.iloc[len(fm_sel):len(fm_sel) + n_tbm - len(tbm_sel)]
            tbm_sel = pd.concat([tbm_sel, extra])

        selected.append(fm_sel)
        selected.append(tbm_sel)

    result = pd.concat(selected, ignore_index=True).drop_duplicates(subset='target_id')
    result = result.head(n_short + n_medium + n_long)
    return result.reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════
# Inference runner
# ═══════════════════════════════════════════════════════════════════════════

def run_inference(target_id: str, query_json: str, env: dict, label: str) -> dict:
    """Run inference via subprocess, return timing and output paths."""
    run_dir = OUTPUT_DIR / target_id / label
    run_dir.mkdir(parents=True, exist_ok=True)

    env = {**os.environ, **env, "OF3_OUTPUT": str(run_dir)}

    t0 = time.time()
    try:
        result = subprocess.run(
            ["bash", LAUNCHER, query_json],
            env=env,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=1800,  # 30 min per target
        )
        elapsed_ms = (time.time() - t0) * 1000

        # Parse PairFormer time from stdout
        timing_ms = None
        for line in result.stdout.split('\n') + result.stderr.split('\n'):
            if 'PairFormer GPU time:' in line:
                m = re.search(r"total=([\d.]+)\s*ms", line)
                if m:
                    timing_ms = float(m.group(1))
                break

        # Fallback: read timing JSON
        if timing_ms is None:
            timing_json = run_dir / 'pairformer_timing.json'
            if timing_json.exists():
                with open(timing_json) as f:
                    timing_ms = float(json.load(f)['pairformer_cuda_time_ms'])

        # Find output structure
        struct_files = list(run_dir.rglob('*sample_1_model.cif'))
        struct_path = str(struct_files[0]) if struct_files else None

        return {
            'success': timing_ms is not None and timing_ms > 0,
            'time_ms': timing_ms,
            'wall_ms': elapsed_ms,
            'struct_path': struct_path,
            'output_dir': str(run_dir),
            'error': None,
        }

    except subprocess.TimeoutExpired:
        return {'success': False, 'time_ms': None, 'wall_ms': None,
                'struct_path': None, 'output_dir': str(run_dir),
                'error': 'TIMEOUT'}
    except Exception as e:
        return {'success': False, 'time_ms': None, 'wall_ms': None,
                'struct_path': None, 'output_dir': str(run_dir),
                'error': str(e)[:200]}


# ═══════════════════════════════════════════════════════════════════════════
# Main benchmark loop
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  SkipFold — CASP16 Benchmark (50 targets)")
    print("=" * 70)

    # Step 1: Load & select targets
    print("\n[1/4] Loading targets...")
    all_targets = load_all_targets()
    print(f"  Found {len(all_targets)} targets: "
          f"Short={len(all_targets[all_targets['length_cat']=='Short'])}, "
          f"Medium={len(all_targets[all_targets['length_cat']=='Medium'])}, "
          f"Long={len(all_targets[all_targets['length_cat']=='Long'])}")

    selected = select_targets(all_targets)
    print(f"  Selected {len(selected)} for benchmark")
    selected.to_csv(DATASET_CSV, index=False)
    print(f"  Dataset saved → {DATASET_CSV}")

    # Step 2: Run baseline and SkipFold
    print(f"\n[2/4] Running inference ({len(selected)} targets)...")

    # ── Checkpoint: load existing results, skip completed targets ──────
    completed_ids = set()
    existing_results = []
    if RESULTS_CSV.exists():
        try:
            existing = pd.read_csv(RESULTS_CSV)
            ok = existing[existing['status'] == 'OK']
            completed_ids = set(ok['target_id'].tolist())
            existing_results = existing.to_dict('records')
            print(f"  Resuming: {len(completed_ids)} targets already completed, "
                  f"{len(selected) - len(completed_ids)} remaining")
        except Exception:
            pass

    results = existing_results.copy()

    for _, row in tqdm(selected.iterrows(), total=len(selected),
                       desc="Benchmarking", unit="target"):
        tid = row['target_id']
        if tid in completed_ids:
            continue
        qjson = row['query_json']
        cat = row['category']
        length = row['length']

        # Run baseline
        bl = run_inference(tid, qjson, BASELINE_ENV, "baseline")
        if not bl['success']:
            results.append({
                'target_id': tid, 'length': length, 'category': cat,
                'baseline_time_ms': None, 'skipfold_time_ms': None,
                'baseline_tm_score': None, 'skipfold_tm_score': None,
                'delta_tm': None, 'speedup_percent': None,
                'status': f"BASELINE_FAILED: {bl.get('error', 'unknown')}",
            })
            pd.DataFrame(results).to_csv(RESULTS_CSV, index=False)  # checkpoint
            continue

        # Run SkipFold
        sf = run_inference(tid, qjson, SKIPFOLD_ENV, "skipfold")

        # Compute TM-scores
        bl_tm = None
        sf_tm = None
        native_pdb = row.get('native_pdb', '')
        if isinstance(native_pdb, float) and np.isnan(native_pdb):
            native_pdb = ''
        if native_pdb and isinstance(native_pdb, str) and os.path.exists(native_pdb):
            # Use native structure as reference
            if bl['struct_path']:
                bl_tm = compute_tm_score(bl['struct_path'], native_pdb)
            if sf['struct_path']:
                sf_tm = compute_tm_score(sf['struct_path'], native_pdb)
        elif bl['struct_path'] and sf['struct_path']:
            # Fallback: compare vs baseline prediction
            sf_tm = compute_tm_score(sf['struct_path'], bl['struct_path'])
            bl_tm = 1.0

        speedup = None
        if bl['time_ms'] and sf['time_ms'] and bl['time_ms'] > 0:
            speedup = (bl['time_ms'] - sf['time_ms']) / bl['time_ms'] * 100

        delta = None
        if bl_tm is not None and sf_tm is not None:
            delta = bl_tm - sf_tm

        status = "OK" if sf['success'] else f"SKIPFOLD_FAILED: {sf.get('error','unknown')}"

        results.append({
            'target_id': tid, 'length': length, 'category': cat,
            'baseline_time_ms': bl['time_ms'],
            'skipfold_time_ms': sf['time_ms'],
            'baseline_tm_score': bl_tm,
            'skipfold_tm_score': sf_tm,
            'delta_tm': delta,
            'speedup_percent': speedup,
            'status': status,
        })
        pd.DataFrame(results).to_csv(RESULTS_CSV, index=False)  # checkpoint

    # Step 3: Load results
    print(f"\n[3/4] Loading results...")
    df = pd.read_csv(RESULTS_CSV)
    print(f"  Loaded {len(df)} rows from {RESULTS_CSV}")

    # Step 4: Summary report
    print(f"\n[4/4] Summary Report")
    print("=" * 70)

    ok = df[df['status'] == 'OK']
    failed = df[df['status'] != 'OK']
    print(f"  Successful: {len(ok)}/{len(df)}")
    if len(failed) > 0:
        print(f"  Failed: {len(failed)} — {list(failed['target_id'])}")

    if len(ok) == 0:
        print("  No successful runs to summarize.")
        return

    def summarize(subset: pd.DataFrame, label: str):
        s = subset[subset['speedup_percent'].notna()]
        t = subset[subset['delta_tm'].notna()]
        print(f"\n  ── {label} ({len(subset)} targets) ──")
        print(f"    Avg Speedup: {s['speedup_percent'].mean():.1f}% "
              f"(range: {s['speedup_percent'].min():.1f}–{s['speedup_percent'].max():.1f}%)")
        print(f"    Avg ΔTM:     {t['delta_tm'].mean():.4f} "
              f"(range: {t['delta_tm'].min():.4f}–{t['delta_tm'].max():.4f})")
        print(f"    Avg Baseline Time: {subset['baseline_time_ms'].mean():.0f} ms")
        print(f"    Avg SkipFold Time: {subset['skipfold_time_ms'].mean():.0f} ms")

    # Overall
    summarize(ok, "OVERALL")

    # By category
    for cat in ['FM', 'TBM']:
        subset = ok[ok['category'] == cat]
        if len(subset) > 0:
            summarize(subset, f"Category={cat}")

    # By length bin
    def length_bin(n):
        if n <= SHORT_MAX: return 'Short'
        if n <= MEDIUM_MAX: return 'Medium'
        return 'Long'

    ok_copy = ok.copy()
    ok_copy['length_bin'] = ok_copy['length'].apply(length_bin)
    for lbin in ['Short', 'Medium', 'Long']:
        subset = ok_copy[ok_copy['length_bin'] == lbin]
        if len(subset) > 0:
            summarize(subset, f"Length={lbin}")

    print(f"\n{'=' * 70}")
    print(f"  Done. Full results: {RESULTS_CSV}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
