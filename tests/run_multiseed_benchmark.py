#!/usr/bin/env python3
"""
run_multiseed_benchmark.py — 3-seed × 50-target CASP16 benchmark.

Runs baseline & SkipFold (0,40,40,40) simultaneously at 3 seeds (42,123,777)
via OF3_SEEDS env var. Computes per-target mean TM ± 95% CI.

Usage:
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate kernel
    cd /home/ubuntu/openfold-3/openfoldkernels
    python3 tests/run_multiseed_benchmark.py
"""

from __future__ import annotations

import json, os, subprocess, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
QUERIES_DIR = REPO_ROOT / "casp16_dataset" / "queries"
OUTPUT_DIR = REPO_ROOT / "benchmark_outputs_multiseed"
RESULTS_CSV = REPO_ROOT / "tests" / "skipfold_multiseed_results.csv"
DATASET_CSV = REPO_ROOT / "tests" / "casp16_dataset.csv"
LAUNCHER = str(REPO_ROOT / "run_openfold_kernels.sh")
SEEDS = "42,123,777"
SEED_LIST = [42, 123, 777]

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
    for m in list(Path(d).rglob("*sample_1*.cif")): return str(m)
    return None

def run_one(target_id, config, warmstart, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    qj = QUERIES_DIR / f"{target_id}.json"
    if not qj.exists(): return {"success": False, "error": f"no query: {target_id}"}
    env = os.environ.copy()
    env.update({"OF3_USE_FA4":"true","OF3_USE_CUEQ":"true","OF3_USE_GRAPH_BUCKETS":"false",
                "OF3_PRECISION":"bf16-mixed","OF3_MSA_SERVER":"false","OF3_OUTPUT":str(out_dir),
                "OF3_NUM_RECYCLES":"3","OF3_SEEDS":SEEDS})
    if warmstart:
        env["OF3_USE_WARMSTART_RECYCLE"] = "true"
        env["OF3_WARMSTART_SCHEDULE"] = "0,40,40,40"
    else:
        env["OF3_USE_WARMSTART_RECYCLE"] = "false"
    print(f"  [{config}] {target_id} (seeds={SEEDS}) ...", flush=True)
    t0 = time.time()
    r = subprocess.run(["bash", LAUNCHER, str(qj)], env=env, cwd=str(REPO_ROOT),
                       capture_output=True, text=True, timeout=7200)
    ok = r.returncode == 0
    if not ok: print(f"    FAILED: {r.stderr[-300:]}")
    return {"target_id":target_id,"config":config,"success":ok,"wall_time_s":time.time()-t0,"output_dir":str(out_dir)}

def main():
    df = pd.read_csv(DATASET_CSV)
    targets = df['target_id'].tolist()
    print(f"Targets: {len(targets)} | Seeds: {SEED_LIST} | "
          f"Runs: {len(targets)*2} (3 seeds per run)")

    all_tms = []
    for tid in targets:
        tdir = OUTPUT_DIR / tid
        # Baseline
        bl_dir = tdir / "baseline"
        if all(find_structure(bl_dir / tid / f"seed_{s}") for s in SEED_LIST):
            print(f"  [{tid}/baseline] cached")
        else:
            run_one(tid, "baseline", False, bl_dir)
        # SkipFold
        sf_dir = tdir / "skipfold"
        if all(find_structure(sf_dir / tid / f"seed_{s}") for s in SEED_LIST):
            print(f"  [{tid}/skipfold] cached")
        else:
            run_one(tid, "skipfold", True, sf_dir)

        # TM-scores per seed
        for s in SEED_LIST:
            sf_pred = find_structure(sf_dir / tid / f"seed_{s}")
            bl_pred = find_structure(bl_dir / tid / f"seed_{s}")
            if sf_pred and bl_pred:
                tm = compute_tm(sf_pred, bl_pred)
                all_tms.append({"target_id": tid, "seed": s, "tm_score": tm})
                print(f"    seed={s}: TM={tm:.4f}" if tm else f"    seed={s}: TM=FAIL")

    # Aggregate
    per_target = defaultdict(list)
    for r in all_tms:
        if r["tm_score"] is not None:
            per_target[r["target_id"]].append(r["tm_score"])

    from scipy import stats as sp
    rows = []
    for tid, tmlist in sorted(per_target.items()):
        arr = np.array(tmlist)
        m, s = arr.mean(), arr.std(ddof=1)
        ci = sp.t.interval(0.95, len(arr)-1, loc=m, scale=s/np.sqrt(len(arr))) if len(arr)>=2 else (m,m)
        rows.append({"target_id":tid,"n":len(arr),"mean":m,"std":s,"ci_lo":ci[0],"ci_hi":ci[1]})
        flag = " SUB-NOISE" if (ci[1]-ci[0]) < 0.02 else ""
        print(f"  {tid}: {m:.4f}+/-{s:.4f} CI=[{ci[0]:.4f},{ci[1]:.4f}]{flag}")

    all_arr = np.array([r["tm_score"] for r in all_tms if r["tm_score"] is not None])
    print(f"\nGLOBAL (n={len(all_arr)}): mean={all_arr.mean():.4f} median={np.median(all_arr):.4f} std={all_arr.std():.4f}")
    noise = np.sum(np.abs(all_arr - 1.0) < 0.02)
    print(f"Within +-0.02 of baseline: {noise}/{len(all_arr)} ({noise/len(all_arr)*100:.1f}%)")

    pd.DataFrame(rows).to_csv(RESULTS_CSV, index=False)
    print(f"\nSaved: {RESULTS_CSV}")

if __name__ == "__main__":
    main()
