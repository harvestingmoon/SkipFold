#!/usr/bin/env python3
"""
sweep_4iter_multi.py — 4-iteration floor sweeps on additional targets.

Extends the T0271s6 validation to M05 (long FM), M01 (long TBM),
S02 (short TBM hard), S17 (short TBM easy), and M14 (medium FM).

Usage:
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate kernel
    cd /home/ubuntu/openfold-3/openfoldkernels
    python3 tests/sweep_4iter_multi.py
"""

from __future__ import annotations

import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_BASE = REPO_ROOT / "sweep_4iter_outputs"
QUERIES_DIR = REPO_ROOT / "casp16_dataset" / "queries"

# Targets: one per category to test generalization
TARGETS = {
    "M05": "Long FM (easy, 2549aa)",
    "M01": "Long TBM (1210aa)",
    "S02": "Short TBM (hard, 147aa)",
    "S17": "Short TBM (easy, 261aa)",
    "M14": "Medium FM (easy, 724aa)",
}

# Sparse skip values for speed (focus on tail)
SKIP_VALUES = [0, 4, 8, 12, 20, 28, 32, 36, 38, 40, 42, 44]

AA3TO1 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E',
          'GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F',
          'PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V'}

def parse_cif_ca(path):
    coords, seq = [], []
    in_atom, ci = False, {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('_atom_site.'):
                in_atom = True; ci[line.split('.')[1]] = len(ci)
                continue
            if in_atom and line.startswith('_') and not line.startswith('_atom_site'):
                break
            if in_atom and line and not line.startswith('_'):
                p = line.split()
                if 'Cartn_x' in ci and len(p) > max(ci['Cartn_x'], ci['Cartn_y'], ci['Cartn_z']):
                    ai = ci.get('label_atom_id', -1)
                    if ai >= 0 and p[ai] == 'CA':
                        coords.append([float(p[ci['Cartn_x']]), float(p[ci['Cartn_y']]), float(p[ci['Cartn_z']])])
                        ri = ci.get('label_comp_id', 1)
                        seq.append(AA3TO1.get(p[ri], 'X') if ri < len(p) else 'X')
    return np.array(coords, dtype=np.float64), ''.join(seq)

def compute_tm(pred, ref):
    try:
        from tmtools import tm_align
        pc, ps = parse_cif_ca(pred); rc, rs = parse_cif_ca(ref)
        ml = min(len(pc), len(rc))
        if ml < 10: return None
        return float(tm_align(pc[:ml], rc[:ml], ps[:ml], rs[:ml]).tm_norm_chain2)
    except: return None

def find_structure(d):
    for m in Path(d).rglob("*sample_1*.cif"): return str(m)
    return None

def _already_done(out_dir, target_id):
    timing = Path(out_dir) / target_id / "seed_42" / "timing.json"
    return timing.exists() and find_structure(out_dir) is not None

def run_config(target_id, schedule, out_dir, query_json):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({"OF3_USE_FA4":"true","OF3_USE_CUEQ":"true","OF3_USE_GRAPH_BUCKETS":"false",
                "OF3_PRECISION":"bf16-mixed","OF3_MSA_SERVER":"false","OF3_OUTPUT":str(out_dir),
                "OF3_NUM_RECYCLES":"3","OF3_USE_WARMSTART_RECYCLE":"true",
                "OF3_WARMSTART_SCHEDULE":schedule,"OF3_INVERT_SKIP":"false"})
    launcher = str(REPO_ROOT / "run_openfold_kernels.sh")
    print(f"    schedule={schedule} ...", flush=True)
    t0 = time.time()
    r = subprocess.run(["bash", launcher, str(query_json)], env=env,
                       cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=3600)
    ok = r.returncode == 0
    if not ok: print(f"      FAILED: {r.stderr[-200:]}")
    return {"schedule": schedule, "success": ok, "wall_s": time.time()-t0}

def main():
    all_results = {}
    for tid, desc in TARGETS.items():
        query_json = QUERIES_DIR / f"{tid}.json"
        if not query_json.exists():
            print(f"SKIP {tid}: no query JSON")
            continue
        tdir = OUTPUT_BASE / tid; tdir.mkdir(parents=True, exist_ok=True)
        print(f"\n{'='*60}\n  {tid} ({desc})\n{'='*60}")

        results = []
        # Reference
        ref_dir = tdir / "ref_4iter"
        if _already_done(ref_dir, tid):
            print(f"  [ref] cached")
        else:
            run_config(tid, "0,0,0,0", ref_dir, query_json)
        results.append({"label":"ref","k":0,"schedule":"0,0,0,0","output_dir":str(ref_dir)})

        # Skip sweep
        for k in SKIP_VALUES:
            if k == 0: continue
            out_dir = tdir / f"skip_{k}"
            if _already_done(out_dir, tid):
                print(f"  [k={k}] cached")
            else:
                run_config(tid, f"0,{k},{k},{k}", out_dir, query_json)
            results.append({"label":f"k={k}","k":k,"schedule":f"0,{k},{k},{k}","output_dir":str(out_dir)})

        # TM-scores
        ref_struct = find_structure(ref_dir)
        if ref_struct:
            ref_tm = compute_tm(ref_struct, ref_struct)  # should be 1.0
            print(f"  Reference TM: {ref_tm:.4f}")
            for r in results:
                pred = find_structure(Path(r["output_dir"]))
                if pred:
                    tm = compute_tm(pred, ref_struct)
                    r["tm"] = tm
                    print(f"    {r['label']:>8}: TM={tm:.4f}" if tm else f"    {r['label']:>8}: FAIL")

        all_results[tid] = results

        # Summary
        print(f"\n  --- {tid} summary ---")
        print(f"  {'k':>6} {'TM':>8} {'%ref':>8}")
        for r in results:
            tm = r.get("tm")
            if tm is not None:
                print(f"  {r['k']:>6} {tm:>8.4f} {tm*100:>7.1f}%")

    # Save
    out_json = OUTPUT_BASE / "multi_4iter_summary.json"
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved: {out_json}")
    print("Done.")

if __name__ == "__main__":
    main()
