#!/usr/bin/env python3
"""
PairFormer Kernel Benchmark
===========================
Compares Fast TMU and Count-HODLR vs OpenFold3 baseline,
both as standalone TMU and as TMU+FA4 (full PairFormer block).

Usage:
    python main_kernels/benchmark_tmu.py --seq-lengths "128,256,384,512,1024"
    python main_kernels/benchmark_tmu.py --with-fa4  # Include FA4 in comparison
"""

import argparse
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent / 'kernels'))  # kernels/
sys.path.insert(0, str(SCRIPT_DIR.parent.parent))   # openfold-3/

import torch
import torch.nn as nn

# ── OpenFold3 baseline ──
try:
    from openfold3.core.model.layers.triangular_multiplicative_update import (
        FusedTriangleMultiplicationOutgoing, FusedTriangleMultiplicationIncoming)
    from openfold3.core.config.default_linear_init_config import fused_tri_mul_init
    HAS_OPENFOLD3 = True
except ImportError:
    HAS_OPENFOLD3 = False
    print("[WARN] openfold3 not installed")

# ── FA4 Triangle Attention ──
try:
    from triangular_attention_cute import TriangleAttentionCuteStartingNode
    HAS_FA4 = True
except ImportError:
    HAS_FA4 = False
    print("[WARN] FA4 attention not available")

# ── Our optimized TMU kernels ──
from triangular_multiplicative_update_v2 import TriangularMultiplicativeUpdateV2


# ═══════════════════════════════════════════════════════════════════════════
#  Minimal PairFormer-like block (TMU + FA4) for end-to-end timing
# ═══════════════════════════════════════════════════════════════════════════

class PairFormerMiniBlock(nn.Module):
    """TMU (outgoing + incoming) + Triangle Attention (starting + ending)."""
    def __init__(self, c_z, c_hidden, use_fast_tmu=False, use_count_hodlr=False,
                 use_fa4=False, tmu_kwargs=None):
        super().__init__()
        self.c_z = c_z
        self.c_hidden = c_hidden
        self.use_fast_tmu = use_fast_tmu
        self.use_count_hodlr = use_count_hodlr
        self.use_fa4 = use_fa4
        
        tmu_kw = tmu_kwargs or {}
        tri_mul_init = fused_tri_mul_init
        
        if use_fast_tmu or use_count_hodlr:
            self.tmu_out = TriangularMultiplicativeUpdateV2(
                c_z, c_hidden, outgoing=True, linear_init_params=tri_mul_init,
                use_bmm=True,
                use_count_hodlr=use_count_hodlr,
                sketch_rank=min(128, c_hidden//2),
                count_hodlr_block_size=128,
                **tmu_kw
            )
            self.tmu_in = TriangularMultiplicativeUpdateV2(
                c_z, c_hidden, outgoing=False, linear_init_params=tri_mul_init,
                use_bmm=True,
                use_count_hodlr=use_count_hodlr,
                sketch_rank=min(128, c_hidden//2),
                sketch_seed=43,
                count_hodlr_block_size=128,
                **tmu_kw
            )
        else:
            self.tmu_out = FusedTriangleMultiplicationOutgoing(
                c_z, c_hidden, linear_init_params=tri_mul_init)
            self.tmu_in = FusedTriangleMultiplicationIncoming(
                c_z, c_hidden, linear_init_params=tri_mul_init)
        
        if use_fa4:
            self.tri_att_start = TriangleAttentionCuteStartingNode(
                c_z, 32, 4, inf=1e9,
                linear_init_params=tri_mul_init, use_fa4=True)
            self.tri_att_end = TriangleAttentionCuteStartingNode(
                c_z, 32, 4, inf=1e9,
                linear_init_params=tri_mul_init, use_fa4=True)
        else:
            self.tri_att_start = TriangleAttentionCuteStartingNode(
                c_z, 32, 4, inf=1e9,
                linear_init_params=tri_mul_init, use_fa4=False)
            self.tri_att_end = TriangleAttentionCuteStartingNode(
                c_z, 32, 4, inf=1e9,
                linear_init_params=tri_mul_init, use_fa4=False)
    
    def forward(self, z, mask):
        z = z + self.tmu_out(z, mask)
        z = z + self.tmu_in(z, mask)
        z = z + self.tri_att_start(z, mask)
        z = z + self.tri_att_end(z, mask)
        return z


# ═══════════════════════════════════════════════════════════════════════════
#  Bench helpers
# ═══════════════════════════════════════════════════════════════════════════

def bench_module(module, *args, warmup=5, iters=30):
    module.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = module(*args)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    
    times = []
    with torch.no_grad():
        for _ in range(iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = module(*args)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
    
    t = torch.tensor(times)
    return {
        "mean_ms": t.mean().item() * 1000, "std_ms": t.std().item() * 1000,
        "peak_mb": torch.cuda.max_memory_allocated() / 1024**2,
        "output": out
    }


# ═══════════════════════════════════════════════════════════════════════════
#  Benchmark: Full PairFormer block (TMU + FA4)
# ═══════════════════════════════════════════════════════════════════════════

def run_pairformer_benchmark(N, c_z=128, c_hidden=256, device="cuda", dtype=torch.bfloat16):
    print(f"\n{'='*80}")
    print(f"PAIRFORMER BLOCK BENCHMARK (TMU + FA4)  |  N={N}")
    print(f"{'='*80}")
    
    torch.manual_seed(42)
    z = torch.randn(1, N, N, c_z, device=device, dtype=dtype) * 0.1
    mask = torch.ones(1, N, N, device=device, dtype=dtype)
    
    results = {}
    has_fa4 = HAS_FA4
    
    # ── Baseline: old TMU + old attention ──
    print("\n[1] Baseline (old TMU + old attention)...")
    baseline = PairFormerMiniBlock(c_z, c_hidden, use_fast_tmu=False, use_count_hodlr=False, use_fa4=False).to(device).eval()
    r = bench_module(baseline, z, mask)
    results["baseline"] = r
    print(f"    {r['mean_ms']:.2f} ± {r['std_ms']:.2f} ms  ({r['peak_mb']:.0f} MB)")
    
    # ── Baseline + FA4 ──
    if has_fa4:
        print("\n[2] Baseline + FA4 Attention...")
        b_fa4 = PairFormerMiniBlock(c_z, c_hidden, use_fast_tmu=False, use_count_hodlr=False, use_fa4=True).to(device).eval()
        r = bench_module(b_fa4, z, mask)
        results["baseline_fa4"] = r
        print(f"    {r['mean_ms']:.2f} ± {r['std_ms']:.2f} ms  ({r['peak_mb']:.0f} MB)")
    
    # ── Fast TMU + FA4 ──
    if has_fa4:
        print("\n[3] Fast TMU (exact) + FA4...")
        ft = PairFormerMiniBlock(c_z, c_hidden, use_fast_tmu=True, use_count_hodlr=False, use_fa4=True).to(device).eval()
        r = bench_module(ft, z, mask)
        results["fast_tmu_fa4"] = r
        print(f"    {r['mean_ms']:.2f} ± {r['std_ms']:.2f} ms  ({r['peak_mb']:.0f} MB)")
    
    # ── Count-HODLR + FA4 ──
    if has_fa4:
        print("\n[4] Count-HODLR (exact diag) + FA4...")
        ch = PairFormerMiniBlock(c_z, c_hidden, use_fast_tmu=False, use_count_hodlr=True, use_fa4=True).to(device).eval()
        r = bench_module(ch, z, mask)
        results["count_hodlr_fa4"] = r
        print(f"    {r['mean_ms']:.2f} ± {r['std_ms']:.2f} ms  ({r['peak_mb']:.0f} MB)")
    
    # ── Summary ──
    print(f"\n{'─'*80}")
    print(f"{'Method':<35} {'Time (ms)':<16} {'Speedup':<10}")
    print(f"{'─'*80}")
    labels = {
        "baseline": "Baseline (old TMU, old attn)",
        "baseline_fa4": "Baseline + FA4",
        "fast_tmu_fa4": "Fast TMU + FA4 (exact)",
        "count_hodlr_fa4": "Count-HODLR + FA4 (exact diag)",
    }
    baseline_ms = results["baseline"]["mean_ms"]
    for name, r in results.items():
        sp = baseline_ms / r["mean_ms"]
        print(f"{labels.get(name,name):<35} {r['mean_ms']:>7.2f} ± {r['std_ms']:<7.2f} {sp:>6.2f}x")
    
    return results



# ═══════════════════════════════════════════════════════════════════════════
#  Benchmark: TMU-only (standalone, no FA4)
# ═══════════════════════════════════════════════════════════════════════════

def run_tmu_only_benchmark(N, c_z=128, c_hidden=256, device="cuda", dtype=torch.bfloat16):
    """TMU-only comparison (no FA4). Shows raw TMU scaling."""
    print(f"\n{'='*80}")
    print(f"TMU-ONLY BENCHMARK  |  N={N}")
    print(f"{'='*80}")
    
    torch.manual_seed(42)
    z = torch.randn(1, N, N, c_z, device=device, dtype=dtype) * 0.1
    mask = torch.ones(1, N, N, device=device, dtype=dtype)
    
    results = {}
    
    if HAS_OPENFOLD3:
        print("\n[1] OpenFold3 Baseline TMU...")
        bl = FusedTriangleMultiplicationOutgoing(c_z, c_hidden, linear_init_params=fused_tri_mul_init).to(device).eval()
        r = bench_module(bl, z, mask)
        results["baseline_tmu"] = r
        print(f"    {r['mean_ms']:.2f} ± {r['std_ms']:.2f} ms")
    
    print("\n[2] Fast TMU (exact, torch.bmm)...")
    ft = TriangularMultiplicativeUpdateV2(c_z, c_hidden, outgoing=True,
        linear_init_params=fused_tri_mul_init, use_bmm=True, use_cutedsl_bmm=True).to(device).eval()
    r = bench_module(ft, z, mask)
    results["fast_tmu"] = r
    print(f"    {r['mean_ms']:.2f} ± {r['std_ms']:.2f} ms")
    
    print("\n[3] Count-HODLR (exact diag + sketched)...")
    ch = TriangularMultiplicativeUpdateV2(c_z, c_hidden, outgoing=True,
        linear_init_params=fused_tri_mul_init, use_bmm=True,
        use_count_hodlr=True, sketch_rank=min(128,c_hidden//2),
        count_hodlr_block_size=128).to(device).eval()
    r = bench_module(ch, z, mask)
    results["count_hodlr"] = r
    print(f"    {r['mean_ms']:.2f} ± {r['std_ms']:.2f} ms")
    
    if "baseline_tmu" in results:
        bl_ms = results["baseline_tmu"]["mean_ms"]
        print(f"\n  Fast TMU:     {bl_ms/r['mean_ms']:.2f}x vs baseline")
        print(f"  Count-HODLR:  {bl_ms/results['count_hodlr']['mean_ms']:.2f}x vs baseline")
    
    return results


# ═══════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="PairFormer Kernel Benchmark")
    parser.add_argument("--seq-lengths", type=str, default="128,256,384,512,768,1024")
    parser.add_argument("--c-z", type=int, default=128)
    parser.add_argument("--c-hidden", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["float32","float16","bfloat16"])
    parser.add_argument("--tmu-only", action="store_true",
                        help="TMU-only benchmark (no FA4)")
    parser.add_argument("--with-fa4", action="store_true",
                        help="Full PairFormer block benchmark (TMU + FA4)")
    args = parser.parse_args()
    
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    
    if not torch.cuda.is_available() and args.device == "cuda":
        print("CUDA not available"); args.device = "cpu"
    
    # Default: run both if FA4 is available
    run_tmu = args.tmu_only or not args.with_fa4
    run_pairformer = args.with_fa4 or (not args.tmu_only and HAS_FA4)
    
    print("="*80)
    print("PairFormer Kernel Benchmark")
    print("="*80)
    print(f"Device: {args.device}")
    if args.device == "cuda": print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"Data: {args.dtype}  |  c_z={args.c_z}  c_hidden={args.c_hidden}")
    print(f"Tests: {'TMU-only' if run_tmu else ''} {'Full Block (+FA4)' if run_pairformer else ''}")
    print("="*80)
    
    seq_lengths = [int(x.strip()) for x in args.seq_lengths.split(",")]
    
    all_tmu = []; all_pf = []
    for N in seq_lengths:
        try:
            if run_tmu:
                r = run_tmu_only_benchmark(N, args.c_z, args.c_hidden, args.device, dtype)
                all_tmu.append((N, r))
            if run_pairformer:
                r = run_pairformer_benchmark(N, args.c_z, args.c_hidden, args.device, dtype)
                all_pf.append((N, r))
        except Exception as e:
            print(f"\n  ERROR at N={N}: {e}")
            import traceback; traceback.print_exc()
    
    # ── Final summary: TMU-only scaling ──
    if all_tmu and "baseline_tmu" in all_tmu[0][1]:
        print(f"\n{'='*80}")
        print("TMU-ONLY SCALING (Speedup vs Baseline TMU)")
        print(f"{'='*80}")
        print(f"{'N':<8} {'Base (ms)':<12} {'Fast TMU':<12} {'Count-HODLR':<14}")
        for N, r in all_tmu:
            bl = r["baseline_tmu"]["mean_ms"]
            ft = bl / r["fast_tmu"]["mean_ms"]
            ch = bl / r["count_hodlr"]["mean_ms"]
            print(f"{N:<8} {bl:>7.2f}     {ft:>5.2f}x       {ch:>5.2f}x")
    
    # ── Final summary: Full block (TMU+FA4) ──
    if all_pf and "baseline_fa4" in all_pf[0][1]:
        print(f"\n{'='*80}")
        print("FULL BLOCK SCALING (TMU + FA4, Speedup vs Baseline)")
        print(f"{'='*80}")
        print(f"{'N':<8} {'Base (ms)':<12} {'Base+FA4':<12} {'FastTMU+FA4':<14} {'CH+FA4':<14}")
        for N, r in all_pf:
            bl = r["baseline"]["mean_ms"]
            bf = bl / r["baseline_fa4"]["mean_ms"]
            ft = bl / r["fast_tmu_fa4"]["mean_ms"]
            ch = bl / r["count_hodlr_fa4"]["mean_ms"]
            print(f"{N:<8} {bl:>7.2f}     {bf:>5.2f}x       {ft:>5.2f}x         {ch:>5.2f}x")
    elif all_pf:
        print(f"\n{'='*80}")
        print("FULL BLOCK (TMU + FA4) — RAW TIMES")
        print(f"{'='*80}")
        print(f"{'N':<8} {'Baseline(ms)':<14} {'Base+FA4(ms)':<14} {'FastTMU+FA4':<14} {'CH+FA4(ms)':<14}")
        for N, r in all_pf:
            bl  = r["baseline"]["mean_ms"]
            bf  = r["baseline_fa4"]["mean_ms"]
            ft  = r["fast_tmu_fa4"]["mean_ms"]
            ch  = r["count_hodlr_fa4"]["mean_ms"]
            print(f"{N:<8} {bl:>8.2f}      {bf:>8.2f}      {ft:>8.2f}      {ch:>8.2f}")
    
    print("\nBenchmark complete.")
    if not HAS_FA4:
        print("Tip: install FA4 attention to see ~2x speedups (--with-fa4)")


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
