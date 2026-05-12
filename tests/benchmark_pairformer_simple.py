#!/usr/bin/env python3
"""
Simple PairFormer Benchmark: Pair Block Comparison

Compares performance of PairBlock optimizations in CuTe vs original implementations.
Focuses specifically on the triangle multiplicative updates and triangle attention
that are actually optimized in the CuTe version.

Usage:
    python benchmark_pairformer_simple.py [--seq-lengths 128,256,384]
"""

import argparse
import sys
import time
from pathlib import Path

import torch

# Setup paths — pairformer_cute lives in main_kernels/ (one level up)
SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR / ".." / "main_kernels"))  # main_kernels/
sys.path.insert(0, str(SCRIPT_DIR / ".."))                   # openfoldkernels/
sys.path.insert(0, str(SCRIPT_DIR / ".." / ".."))            # openfold-3/

from pairformer_cute import PairformerBlockCute
from augmented_biased_attention import AugmentedBiasedAttention


def benchmark_module(module, z, pair_mask, warmup=3, iters=10):
    """Benchmark a module's forward pass."""
    module.eval()
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = module(z, pair_mask)
    
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    
    # Benchmark
    times = []
    with torch.no_grad():
        for _ in range(iters):
            start = time.perf_counter()
            z_out = module(z, pair_mask)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
    
    times_tensor = torch.tensor(times)
    peak_mem = torch.cuda.max_memory_allocated() / (1024**2)  # MB
    
    return {
        "mean_ms": times_tensor.mean().item() * 1000,
        "std_ms": times_tensor.std().item() * 1000,
        "min_ms": times_tensor.min().item() * 1000,
        "peak_memory_mb": peak_mem,
        "output": z_out,
    }


def benchmark_attention(attn_fn, q, k, v, bias, warmup=3, iters=10):
    """Benchmark an attention function."""
    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = attn_fn(q, k, v, bias)
    
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    
    # Benchmark
    times = []
    with torch.no_grad():
        for _ in range(iters):
            start = time.perf_counter()
            out = attn_fn(q, k, v, bias)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
    
    times_tensor = torch.tensor(times)
    peak_mem = torch.cuda.max_memory_allocated() / (1024**2)  # MB
    
    return {
        "mean_ms": times_tensor.mean().item() * 1000,
        "std_ms": times_tensor.std().item() * 1000,
        "min_ms": times_tensor.min().item() * 1000,
        "peak_memory_mb": peak_mem,
        "output": out,
    }


def run_comparison(batch=2, N=256, c_z=128, c_hidden=128, device="cuda", dtype=torch.bfloat16):
    """Run comparison for one configuration."""
    print(f"\n{'='*80}")
    print(f"Configuration: batch={batch}, N={N}, c_z={c_z}, c_hidden={c_hidden}, dtype={dtype}")
    print(f"{'='*80}")
    
    # Create test inputs (use bf16 for FA4 compatibility)
    torch.manual_seed(42)
    z = torch.randn(batch, N, N, c_z, device=device, dtype=dtype) * 0.1
    pair_mask = torch.ones(batch, N, N, device=device, dtype=dtype)
    
    results = {}
    
    # Baseline: No optimizations
    print("\n[1/4] Baseline (no optimizations)...")
    baseline = PairformerBlockCute(
        c_z=c_z,
        c_hidden_mul=c_hidden,
        c_hidden_pair_att=32,
        no_heads_pair=4,
        transition_type="swiglu",
        transition_n=4,
        pair_dropout=0.0,
        fuse_projection_weights=False,
        inf=1e9,
        use_fa4_triangle_attention=False,
        use_fast_triangle_multiplication=False,
    ).to(device).eval()
    
    baseline_result = benchmark_module(baseline, z, pair_mask)
    results["baseline"] = baseline_result
    print(f"  Time: {baseline_result['mean_ms']:.2f} ± {baseline_result['std_ms']:.2f} ms")
    print(f"  Memory: {baseline_result['peak_memory_mb']:.1f} MB")
    baseline_output = baseline_result["output"]
    
    # With FA4 triangle attention
    print("\n[2/4] + FA4 Triangle Attention...")
    fa4_model = PairformerBlockCute(
        c_z=c_z,
        c_hidden_mul=c_hidden,
        c_hidden_pair_att=32,
        no_heads_pair=4,
        transition_type="swiglu",
        transition_n=4,
        pair_dropout=0.0,
        fuse_projection_weights=False,
        inf=1e9,
        use_fa4_triangle_attention=True,
        use_fast_triangle_multiplication=False,
    ).to(device).eval()
    
    fa4_result = benchmark_module(fa4_model, z, pair_mask)
    speedup = baseline_result["mean_ms"] / fa4_result["mean_ms"]
    rel_err = torch.linalg.norm(baseline_output - fa4_result["output"]) / torch.linalg.norm(baseline_output)
    results["fa4"] = fa4_result
    print(f"  Time: {fa4_result['mean_ms']:.2f} ± {fa4_result['std_ms']:.2f} ms")
    print(f"  Speedup: {speedup:.2f}x | Rel Error: {rel_err:.2e}")
    
    # FastBMM (no FA4) — exact TMU, old attention
    print("\n[3/7] + FastBMM (exact TMU, no FA4)...")
    fast_no_fa4_model = PairformerBlockCute(
        c_z=c_z, c_hidden_mul=c_hidden, c_hidden_pair_att=32,
        no_heads_pair=4, transition_type="swiglu", transition_n=4,
        pair_dropout=0.0, fuse_projection_weights=False, inf=1e9,
        use_fa4_triangle_attention=False,
        use_fast_triangle_multiplication=True,
        use_cutedsl_triangle_multiplication=True,
    ).to(device).eval()
    fast_no_fa4_result = benchmark_module(fast_no_fa4_model, z, pair_mask)
    speedup = baseline_result["mean_ms"] / fast_no_fa4_result["mean_ms"]
    rel_err = torch.linalg.norm(baseline_output - fast_no_fa4_result["output"]) / torch.linalg.norm(baseline_output)
    results["fast_tmu_no_fa4"] = fast_no_fa4_result
    print(f"  Time: {fast_no_fa4_result['mean_ms']:.2f} ± {fast_no_fa4_result['std_ms']:.2f} ms")
    print(f"  Speedup: {speedup:.2f}x | Rel Error: {rel_err:.2e}")
    
    # FastBMM + FA4
    print("\n[4/7] + FastBMM + FA4...")
    fast_tmu_model = PairformerBlockCute(
        c_z=c_z, c_hidden_mul=c_hidden, c_hidden_pair_att=32,
        no_heads_pair=4, transition_type="swiglu", transition_n=4,
        pair_dropout=0.0, fuse_projection_weights=False, inf=1e9,
        use_fa4_triangle_attention=True,
        use_fast_triangle_multiplication=True,
        use_cutedsl_triangle_multiplication=True,
    ).to(device).eval()
    fast_result = benchmark_module(fast_tmu_model, z, pair_mask)
    speedup = baseline_result["mean_ms"] / fast_result["mean_ms"]
    rel_err = torch.linalg.norm(baseline_output - fast_result["output"]) / torch.linalg.norm(baseline_output)
    results["fast_tmu"] = fast_result
    print(f"  Time: {fast_result['mean_ms']:.2f} ± {fast_result['std_ms']:.2f} ms")
    print(f"  Speedup: {speedup:.2f}x | Rel Error: {rel_err:.2e}")
    
    # Count-HODLR variants
    if c_hidden >= 128:
        sketch_rank = 32  # r=32 < c_hidden=128 → 2× TMU speedup (real model config)
        hodlr_block = 128
        hodlr_min_tokens = 0  # force HODLR always for benchmark
        
        # Count-HODLR (no FA4)
        print(f"\n[5/7] + Count-HODLR (no FA4, sketch={sketch_rank}, block={hodlr_block})...")
        ch_no_fa4 = PairformerBlockCute(
            c_z=c_z, c_hidden_mul=c_hidden, c_hidden_pair_att=32,
            no_heads_pair=4, transition_type="swiglu", transition_n=4,
            pair_dropout=0.0, fuse_projection_weights=False, inf=1e9,
            use_fa4_triangle_attention=False,
            use_fast_triangle_multiplication=True,
            use_cutedsl_triangle_multiplication=True,
            use_count_hodlr_triangle_multiplication=True,
            triangle_sketch_rank=sketch_rank,
            triangle_count_hodlr_block_size=hodlr_block,
            triangle_count_hodlr_min_tokens=hodlr_min_tokens,
        ).to(device).eval()
        ch_no_fa4_result = benchmark_module(ch_no_fa4, z, pair_mask)
        speedup = baseline_result["mean_ms"] / ch_no_fa4_result["mean_ms"]
        rel_err = torch.linalg.norm(baseline_output - ch_no_fa4_result["output"]) / torch.linalg.norm(baseline_output)
        results["count_hodlr_no_fa4"] = ch_no_fa4_result
        print(f"  Time: {ch_no_fa4_result['mean_ms']:.2f} ± {ch_no_fa4_result['std_ms']:.2f} ms")
        print(f"  Speedup: {speedup:.2f}x | Rel Error: {rel_err:.2e}")
        
        # Count-HODLR + FA4
        print(f"\n[6/7] + Count-HODLR + FA4...")
        ch_model = PairformerBlockCute(
            c_z=c_z, c_hidden_mul=c_hidden, c_hidden_pair_att=32,
            no_heads_pair=4, transition_type="swiglu", transition_n=4,
            pair_dropout=0.0, fuse_projection_weights=False, inf=1e9,
            use_fa4_triangle_attention=True,
            use_fast_triangle_multiplication=True,
            use_cutedsl_triangle_multiplication=True,
            use_count_hodlr_triangle_multiplication=True,
            triangle_sketch_rank=sketch_rank,
            triangle_count_hodlr_block_size=hodlr_block,
            triangle_count_hodlr_min_tokens=hodlr_min_tokens,
        ).to(device).eval()
        ch_result = benchmark_module(ch_model, z, pair_mask)
        speedup = baseline_result["mean_ms"] / ch_result["mean_ms"]
        rel_err = torch.linalg.norm(baseline_output - ch_result["output"]) / torch.linalg.norm(baseline_output)
        results["count_hodlr"] = ch_result
        print(f"  Time: {ch_result['mean_ms']:.2f} ± {ch_result['std_ms']:.2f} ms")
        print(f"  Speedup: {speedup:.2f}x | Rel Error: {rel_err:.2e}")
    
    # Summary table
    print(f"\n{'='*80}")
    print("Summary")
    print(f"{'='*80}")
    print(f"{'Variant':<30} {'Time (ms)':<18} {'Speedup':<12} {'Memory (MB)':<12}")
    print(f"{'-'*80}")
    
    for name, result in results.items():
        speedup = baseline_result["mean_ms"] / result["mean_ms"]
        variant_name = {
            "baseline": "Baseline",
            "fast_tmu_no_fa4": "+ FastBMM (no FA4)",
            "fa4": "+ FA4 Only",
            "fast_tmu": "+ FastBMM + FA4",
            "count_hodlr_no_fa4": "+ Count-HODLR (no FA4)",
            "count_hodlr": "+ Count-HODLR + FA4",
            "count_hodlr_no_fa4": "+ Count-HODLR (NO FA4)",
        }.get(name, name)
        
        print(f"{variant_name:<30} {result['mean_ms']:>7.2f} ± {result['std_ms']:<7.2f} "
              f"{speedup:>8.2f}x    {result['peak_memory_mb']:>8.1f}")
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-lengths", type=str, default="128,256,384",
                        help="Comma-separated sequence lengths to test")
    parser.add_argument("--batch", type=int, default=2, help="Batch size")
    parser.add_argument("--c-z", type=int, default=128, help="Pair channel dimension")
    parser.add_argument("--c-hidden", type=int, default=256, 
                        help="Hidden dimension")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--dtype", type=str, default="bfloat16", 
                        choices=["float32", "float16", "bfloat16"],
                        help="Data type (bf16 required for FA4)")
    
    args = parser.parse_args()
    
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[args.dtype]
    
    if not torch.cuda.is_available() and args.device == "cuda":
        print("CUDA not available, using CPU")
        args.device = "cpu"
    
    print("="*80)
    print("PairFormer Pair Block Benchmark")
    print("="*80)
    print(f"Device: {args.device}")
    if args.device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"Data Type: {args.dtype}")
    print(f"Testing sequence lengths: {args.seq_lengths}")
    print("="*80)
    
    seq_lengths = [int(x.strip()) for x in args.seq_lengths.split(",")]
    
    all_results = []
    for N in seq_lengths:
        try:
            results = run_comparison(
                batch=args.batch,
                N=N,
                c_z=args.c_z,
                c_hidden=args.c_hidden,
                device=args.device,
                dtype=dtype,
            )
            all_results.append((N, results))
        except Exception as e:
            print(f"\nERROR at N={N}: {e}")
            import traceback
            traceback.print_exc()
    
    # Final summary across all N
    print("\n" + "="*80)
    print("Final Summary: Speedup vs Baseline")
    print("="*80)
    print(f"{'N':<10} {'FA4':<10} {'FastBMM':<10} {'+FA4':<10} {'CH':<10} {'CH+FA4':<10}")
    print("-"*80)
    
    for N, results in all_results:
        bl = results["baseline"]["mean_ms"]
        fa4 = bl / results["fa4"]["mean_ms"]
        fb = bl / results["fast_tmu_no_fa4"]["mean_ms"]
        ff = bl / results["fast_tmu"]["mean_ms"]
        ch = bl / results["count_hodlr_no_fa4"]["mean_ms"] if "count_hodlr_no_fa4" in results else 0
        cf = bl / results["count_hodlr"]["mean_ms"] if "count_hodlr" in results else 0
        ch_str = f"{ch:.2f}x" if ch > 0 else "N/A"
        cf_str = f"{cf:.2f}x" if cf > 0 else "N/A"
        print(f"{N:<10} {fa4:>5.2f}x    {fb:>5.2f}x    {ff:>5.2f}x    {ch_str:>6}    {cf_str:>6}")
    
    print("\nBenchmark complete!")


if __name__ == "__main__":
    main()
