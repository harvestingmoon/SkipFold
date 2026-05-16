#!/usr/bin/env python3
"""
Nyström-HODLR: System-Level Scaling Analysis
=============================================
Combines TMU microbenchmark, PairFormer block benchmark, and full-inference
PairFormer GPU timer into one scaling table.

Usage:
    python3 bench_pairformer_scale.py [--divisors 4,5] [--synthetic-n ...] [--targets ...]
"""

import argparse, json, subprocess, sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent.parent  # openfoldkernels/
TESTS_DIR  = SCRIPT_DIR / "tests"

def run(cmd: str, cwd=None, env=None):
    """Run shell command, return stdout+stderr."""
    result = subprocess.run(cmd, shell=True, cwd=cwd or str(SCRIPT_DIR),
                           capture_output=True, text=True, env=env, timeout=1800)
    return result.stdout + result.stderr

def parse_tmu_ms(output: str, N: int) -> tuple[float | None, float | None]:
    """Extract exact and approx times from bench_tmu.py output for a given N."""
    for line in output.splitlines():
        parts = line.strip().split()
        if len(parts) >= 3 and parts[0].isdigit() and int(parts[0]) == N:
            try:
                t_exact  = float(parts[1].replace("OOM", "")) if parts[1] != "OOM" else None
                t_approx = float(parts[2].replace("OOM", "")) if parts[2] != "OOM" else None
                return t_exact, t_approx
            except ValueError:
                pass
    return None, None

def parse_block_speedups(output: str, N: int) -> dict | None:
    """Extract FA4 and CH+FA4 speedups from PairFormer block benchmark."""
    for line in output.splitlines():
        parts = line.strip().split()
        if len(parts) >= 3 and parts[0].isdigit() and int(parts[0]) == N:
            try:
                return {
                    "N": N, "fa4_sp": parts[1], "fm_sp": parts[2],
                    "pfa4_sp": parts[3], "ch_sp": parts[4], "chfa4_sp": parts[5],
                }
            except (ValueError, IndexError):
                pass
    return None

def main():
    parser = argparse.ArgumentParser(description="Nyström-HODLR Scaling Analysis")
    parser.add_argument("--divisors", default="4",
        help="Sampling divisors (comma-sep, default=4)")
    parser.add_argument("--synthetic-n", default="256,384,512,640,768,896,1024,1182,1536,2048",
        help="Synthetic N values for TMU + PairFormer block benchmarks")
    parser.add_argument("--targets", default="T0271s6",
        help="CASP16 target IDs for full-inference PairFormer timer (comma-sep)")
    parser.add_argument("--out-dir", default="./scale_bench",
        help="Output directory for results")
    parser.add_argument("--skip-inference", action="store_true",
        help="Skip full inference (synthetic benchmarks only)")
    parser.add_argument("--no-msa", action="store_true",
        help="Use cached MSAs for inference (must run without this flag first)")
    args = parser.parse_args()

    divisors = [int(x.strip()) for x in args.divisors.split(",")]
    Ns       = [int(x.strip()) for x in args.synthetic_n.split(",")]
    targets  = [x.strip() for x in args.targets.split(",")]
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 85)
    print("  Nyström-HODLR: System-Level Scaling Analysis")
    print("=" * 85)
    print(f"  Divisors: {divisors}   N values: {Ns}   Targets: {targets}")
    print()

    # ── Phase 1: Synthetic benchmarks ─────────────────────────────────────
    print("[Phase 1] TMU + PairFormer block benchmarks")
    scale_data = {}  # (div, N) → {tmu_exact, tmu_approx, block_sp}

    for div in divisors:
        print(f"\n  div={div} ──")
        base_env = {"PATH": __import__("os").environ["PATH"]}

        # 1a: TMU microbenchmark
        tmu_env = {**base_env,
            "SAMPLING_DIVISOR": str(div),
            "USE_NYSTROM": "true"}
        try:
            tmu_out = run(
                f"cd {TESTS_DIR} && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                f"python3 bench_tmu.py", env=tmu_env)
        except Exception as e:
            print(f"    bench_tmu failed: {e}")
            continue

        for N in Ns:
            tex, tap = parse_tmu_ms(tmu_out, N)
            key = (div, N)
            scale_data[key] = {"N": N, "div": div, "tmu_exact": tex, "tmu_approx": tap}
            if tex and tap and tap > 0:
                su = tex / tap
                sp_str = f"{su:.2f}×"
            elif tap:
                sp_str = "N/A"
            else:
                sp_str = "OOM"
            print(f"    N={N:<6}  TMU exact={tex or 'OOM':>8}  "
                  f"Nyström={tap or 'OOM':>8}  speedup={sp_str}")

        # 1b: PairFormer block benchmark
        block_cmd = (f"cd {TESTS_DIR} && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    f"bash run_pairformer.sh "
                    f"\"{','.join(str(n) for n in Ns)}\" 1 128 128 true {div}")
        try:
            block_out = run(block_cmd, env=base_env)
        except Exception:
            block_out = ""
        for N in Ns:
            sp = parse_block_speedups(block_out, N)
            if sp and (div, N) in scale_data:
                scale_data[(div, N)]["block_chfa4_sp"] = sp.get("chfa4_sp", "?")
            if sp:
                print(f"    N={N:<6}  Block  FA4={sp.get('fa4_sp','?'):>5}  "
                      f"CH={sp.get('ch_sp','?'):>5}  CH+FA4={sp.get('chfa4_sp','?'):>5}")

    # ── Phase 2: Full inference with PairFormer CUDA timer ──────────────────
    if not args.skip_inference:
        print(f"\n[Phase 2] Full inference with PairFormer GPU timer")
        pf_results = {}  # (div, target) → pf_time_s

        use_msa = "--no-msa" if args.no_msa else ""
        for div in divisors:
            pf_results[div] = {}
            for tid in targets:
                print(f"  div={div} target={tid}...", end=" ", flush=True)
                qpath = out_root / "queries" / f"{tid}.json"
                infer_dir = out_root / f"infer_div{div}"

                acc_cmd = (f"cd {str(SCRIPT_DIR)} && "
                          f"python3 tests/accuracy_test.py "
                          f"--targets {tid} --out-dir {infer_dir} {use_msa}")
                try:
                    acc_out = run(acc_cmd)
                except Exception as e:
                    print(f"FAILED ({e})")
                    continue

                # Read pairformer timing from hodlr_only config
                pf_json = infer_dir / "results_hodlr_only" / "pairformer_timing.json"
                if pf_json.exists():
                    pf = json.loads(pf_json.read_text())
                    pf_s = pf.get("pairformer_cuda_time_s", 0)
                    pf_results[div][tid] = pf_s
                    print(f"PairFormer={pf_s:.1f}s")
                else:
                    base_pf = infer_dir / "results_baseline" / "pairformer_timing.json"
                    pf_s = None
                    if base_pf.exists():
                        pf_s = json.loads(base_pf.read_text()).get("pairformer_cuda_time_s", 0)
                    pf_results[div][tid] = pf_s
                    print(f"PF={pf_s or 'N/A'}")

    # ── Phase 3: Combined output table ──────────────────────────────────────
    print("\n" + "=" * 95)
    print("  COMBINED RESULTS")
    print("=" * 95)
    print(f"  {'N':>6}  {'TMU_ex':>8}  {'TMU_ny':>8}  {'TMU_×':>7}  "
          f"{'Block_×':>8}  {'PF_GHz':>8}  {'Note':}")
    print("  " + "-" * 80)

    for (div, N) in sorted(scale_data.keys()):
        d = scale_data.get((div, N), {})
        tex, tap = d.get("tmu_exact"), d.get("tmu_approx")
        bsp = d.get("block_chfa4_sp", "?")
        tex_s = f"{tex:>6.1f}ms" if tex else "    OOM"
        tap_s = f"{tap:>6.1f}ms" if tap else "    OOM"
        su_s = f"{tex/tap:.2f}×" if tex and tap and tap > 0 else "  N/A"
        note = ""
        if not args.skip_inference and div in pf_results:
            # Show end-to-end pairformer times for targets near this N
            for tid in targets:
                pf_s = pf_results[div].get(tid)
                if pf_s:
                    note += f" {tid}={pf_s:.1f}s"
        print(f"  {N:>6}  {tex_s:>8}  {tap_s:>8}  {su_s:>7}  "
              f"{bsp:>8}  {'':>8}  {note}")

    print("=" * 95)
    print(f"  Results saved to: {out_root}")
    json_path = out_root / "scale_results.json"
    json_path.write_text(json.dumps({"scale_data": {str(k): v for k, v in scale_data.items()},
                                   "pf_results": pf_results}, indent=2))
    print(f"  JSON: {json_path}")


if __name__ == "__main__":
    main()
