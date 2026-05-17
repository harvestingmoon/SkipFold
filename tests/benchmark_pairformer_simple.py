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


def run_comparison(batch=2, N=256, c_z=128, c_hidden=128, sketch_rank=128, nystrom=False, sampling_divisor=3, use_fp8=False, use_cueq=False, use_graph_buckets=False, device="cuda", dtype=torch.bfloat16):
    """Run comparison for one configuration."""
    print(f"\n{'='*80}")
    print(f"Configuration: batch={batch}, N={N}, c_z={c_z}, c_hidden={c_hidden}, dtype={dtype}"
          + (f", FP8" if use_fp8 else "")
          + (f", cuEquivariance" if use_cueq else "")
          + (f", GraphBuckets" if use_graph_buckets else ""))
    print(f"{'='*80}")

    # ── Initialize precision policy BEFORE constructing any modules ──────
    if use_fp8:
        try:
            from precision_policy import PrecisionPolicy, set_precision_policy
            policy = PrecisionPolicy(
                use_fp8_transition=True,
                default_dtype=dtype,
                accumulate_dtype=torch.float32,
            )
            set_precision_policy(policy)
            for w in policy.validate():
                print(f"  [policy] {w}")
        except ImportError:
            print("  [warn] precision_policy not importable, FP8 disabled")
            use_fp8 = False
    
    # Create test inputs (use bf16 for FA4 compatibility)
    torch.manual_seed(42)
    z = torch.randn(batch, N, N, c_z, device=device, dtype=dtype) * 0.1
    pair_mask = torch.ones(batch, N, N, device=device, dtype=dtype)
    
    results = {}
    
    def _safe(name, make_fn):
        try:
            m = make_fn().to(device).eval()
            r = benchmark_module(m, z, pair_mask)
            results[name] = r
            return r
        except (RuntimeError, torch.OutOfMemoryError):
            torch.cuda.empty_cache()
            import gc; gc.collect()
            print(f"  ⚠ {name} — OOM, skipping")
            return None
    
    # Baseline
    print("\n[1/4] Baseline (no optimizations)...")
    r = _safe("baseline", lambda: PairformerBlockCute(
        c_z=c_z, c_hidden_mul=c_hidden, c_hidden_pair_att=32, no_heads_pair=4,
        transition_type="swiglu", transition_n=4, pair_dropout=0.0,
        fuse_projection_weights=False, inf=1e9,
        use_fa4_triangle_attention=False, use_fast_triangle_multiplication=False,
        use_fp8_pair_transition=use_fp8,
            use_cueq_triangle_multiplication=use_cueq))
    # Don't abort — FA4 variants may survive even if baseline OOMs
    if r:
        print(f"  Time: {r['mean_ms']:.2f} ± {r['std_ms']:.2f} ms  Mem: {r['peak_memory_mb']:.0f} MB")
    
    def _speedup(key):
        if key not in results or results[key] is None: return None
        if "baseline" not in results or results["baseline"] is None: return None
        return results["baseline"]["mean_ms"] / results[key]["mean_ms"]
    
    # FA4
    print("\n[2/4] + FA4 Triangle Attention...")
    r = _safe("fa4", lambda: PairformerBlockCute(
        c_z=c_z, c_hidden_mul=c_hidden, c_hidden_pair_att=32, no_heads_pair=4,
        transition_type="swiglu", transition_n=4, pair_dropout=0.0,
        fuse_projection_weights=False, inf=1e9,
        use_fa4_triangle_attention=True, use_fast_triangle_multiplication=False,
        use_fp8_pair_transition=use_fp8,
            use_cueq_triangle_multiplication=use_cueq))
    if r:
        su = _speedup("fa4")
        print(f"  Time: {r['mean_ms']:.2f} ± {r['std_ms']:.2f} ms"
              + (f"  Speedup: {su:.2f}x" if su else ""))
    
    # FastBMM
    print("\n[3/7] + FastBMM (exact TMU, no FA4)...")
    r = _safe("fast_tmu_no_fa4", lambda: PairformerBlockCute(
        c_z=c_z, c_hidden_mul=c_hidden, c_hidden_pair_att=32, no_heads_pair=4,
        transition_type="swiglu", transition_n=4, pair_dropout=0.0,
        fuse_projection_weights=False, inf=1e9,
        use_fa4_triangle_attention=False, use_fast_triangle_multiplication=True,
        use_cutedsl_triangle_multiplication=True,
        use_fp8_pair_transition=use_fp8,
            use_cueq_triangle_multiplication=use_cueq))
    if r:
        su = _speedup("fast_tmu_no_fa4")
        print(f"  Time: {r['mean_ms']:.2f} ± {r['std_ms']:.2f} ms"
              + (f"  Speedup: {su:.2f}x" if su else ""))
    
    # FastBMM+FA4
    print("\n[4/7] + FastBMM + FA4...")
    r = _safe("fast_tmu", lambda: PairformerBlockCute(
        c_z=c_z, c_hidden_mul=c_hidden, c_hidden_pair_att=32, no_heads_pair=4,
        transition_type="swiglu", transition_n=4, pair_dropout=0.0,
        fuse_projection_weights=False, inf=1e9,
        use_fa4_triangle_attention=True, use_fast_triangle_multiplication=True,
        use_cutedsl_triangle_multiplication=True,
        use_fp8_pair_transition=use_fp8,
            use_cueq_triangle_multiplication=use_cueq))
    if r:
        su = _speedup("fast_tmu")
        print(f"  Time: {r['mean_ms']:.2f} ± {r['std_ms']:.2f} ms"
              + (f"  Speedup: {su:.2f}x" if su else ""))
    
    # Nyström-HODLR variants
    if c_hidden >= 128:
        hodlr_block = 128
        hodlr_min_tokens = 0
        
        print(f"\n[5/8] + Nyström-HODLR (no FA4, {'Nyström div='+str(sampling_divisor) if nystrom else 'sketch='+str(sketch_rank)})...")
        r = _safe("nystrom_hodlr_no_fa4", lambda: PairformerBlockCute(
            c_z=c_z, c_hidden_mul=c_hidden, c_hidden_pair_att=32, no_heads_pair=4,
            transition_type="swiglu", transition_n=4, pair_dropout=0.0,
            fuse_projection_weights=False, inf=1e9,
            use_fa4_triangle_attention=False, use_fast_triangle_multiplication=True,
            use_cutedsl_triangle_multiplication=True, use_count_hodlr_triangle_multiplication=True,
            triangle_sketch_rank=sketch_rank, triangle_count_hodlr_block_size=hodlr_block,
            triangle_count_hodlr_min_tokens=hodlr_min_tokens,
            use_nystrom_triangle_multiplication=nystrom,
            triangle_sampling_divisor=sampling_divisor,
            use_fp8_pair_transition=use_fp8,
            use_cueq_triangle_multiplication=use_cueq))
        if r:
            su = _speedup("nystrom_hodlr_no_fa4")
            print(f"  Time: {r['mean_ms']:.2f} ± {r['std_ms']:.2f} ms"
                  + (f"  Speedup: {su:.2f}x" if su else ""))
        
        print(f"\n[6/8] + Nyström-HODLR + FA4...")
        r = _safe("nystrom_hodlr", lambda: PairformerBlockCute(
            c_z=c_z, c_hidden_mul=c_hidden, c_hidden_pair_att=32, no_heads_pair=4,
            transition_type="swiglu", transition_n=4, pair_dropout=0.0,
            fuse_projection_weights=False, inf=1e9,
            use_fa4_triangle_attention=True, use_fast_triangle_multiplication=True,
            use_cutedsl_triangle_multiplication=True, use_count_hodlr_triangle_multiplication=True,
            triangle_sketch_rank=sketch_rank, triangle_count_hodlr_block_size=hodlr_block,
            triangle_count_hodlr_min_tokens=hodlr_min_tokens,
            use_nystrom_triangle_multiplication=nystrom,
            triangle_sampling_divisor=sampling_divisor,
            use_fp8_pair_transition=use_fp8,
            use_cueq_triangle_multiplication=use_cueq))
        if r:
            su = _speedup("nystrom_hodlr")
            print(f"  Time: {r['mean_ms']:.2f} ± {r['std_ms']:.2f} ms"
                  + (f"  Speedup: {su:.2f}x" if su else ""))

        # ── SAD-HODLR variants ──────────────────────────────────────────
        sad_dilation = 4
        sad_anchor_width = 16
        sad_layer_idx = 24  # simulate being in refinement range

        print(f"\n[7/8] + SAD-HODLR d={sad_dilation} (no FA4)...")
        sad_block_no_fa4 = _safe("sad_hodlr_no_fa4", lambda: PairformerBlockCute(
            c_z=c_z, c_hidden_mul=c_hidden, c_hidden_pair_att=32, no_heads_pair=4,
            transition_type="swiglu", transition_n=4, pair_dropout=0.0,
            fuse_projection_weights=False, inf=1e9,
            use_fa4_triangle_attention=False, use_fast_triangle_multiplication=True,
            use_cutedsl_triangle_multiplication=True,
            use_sad_hodlr_triangle_multiplication=True,
            triangle_sad_dilation=sad_dilation,
            triangle_sad_anchor_width=sad_anchor_width,
            use_count_hodlr_triangle_multiplication=True,
            triangle_count_hodlr_block_size=hodlr_block,
            triangle_count_hodlr_min_tokens=hodlr_min_tokens,
            use_nystrom_triangle_multiplication=False,
            use_fp8_pair_transition=use_fp8,
            use_cueq_triangle_multiplication=use_cueq))
        if sad_block_no_fa4:
            # Manually set layer index since no PairFormerStack
            sad_block_no_fa4["output"]._bid = None  # we use the module, not output
            su = _speedup("sad_hodlr_no_fa4")
            print(f"  Time: {sad_block_no_fa4['mean_ms']:.2f} ± {sad_block_no_fa4['std_ms']:.2f} ms"
                  + (f"  Speedup: {su:.2f}x" if su else ""))

        print(f"\n[8/8] + SAD-HODLR + FA4...")
        sad_block_fa4 = _safe("sad_hodlr", lambda: PairformerBlockCute(
            c_z=c_z, c_hidden_mul=c_hidden, c_hidden_pair_att=32, no_heads_pair=4,
            transition_type="swiglu", transition_n=4, pair_dropout=0.0,
            fuse_projection_weights=False, inf=1e9,
            use_fa4_triangle_attention=True, use_fast_triangle_multiplication=True,
            use_cutedsl_triangle_multiplication=True,
            use_sad_hodlr_triangle_multiplication=True,
            triangle_sad_dilation=sad_dilation,
            triangle_sad_anchor_width=sad_anchor_width,
            use_count_hodlr_triangle_multiplication=True,
            triangle_count_hodlr_block_size=hodlr_block,
            triangle_count_hodlr_min_tokens=hodlr_min_tokens,
            use_nystrom_triangle_multiplication=False,
            use_fp8_pair_transition=use_fp8,
            use_cueq_triangle_multiplication=use_cueq))
        if sad_block_fa4:
            su = _speedup("sad_hodlr")
            print(f"  Time: {sad_block_fa4['mean_ms']:.2f} ± {sad_block_fa4['std_ms']:.2f} ms"
                  + (f"  Speedup: {su:.2f}x" if su else ""))
    
    # ── Variant display names (must be defined before graph-bucket section) ─
    variant_names = {
        "baseline": "Baseline",
        "fa4": "+ FA4 Only",
        "fast_tmu_no_fa4": "+ FastBMM (no FA4)",
        "fast_tmu": "+ FastBMM + FA4",
        "nystrom_hodlr_no_fa4": "+ Nyström-HODLR (no FA4)",
        "nystrom_hodlr": "+ Nyström-HODLR + FA4",
        "sad_hodlr_no_fa4": "+ SAD-HODLR (no FA4)",
        "sad_hodlr": "+ SAD-HODLR + FA4",
    }

    # ── CUDA Graph Bucketing benchmark ─────────────────────────────────
    if use_graph_buckets and "fast_tmu" in results and results["fast_tmu"] is not None:
        print(f"\n[Graph] CUDA Graph capture + replay (FastBMM+FA4, N={N})...")
        try:
            from graph_buckets import GraphBucketManager
            mgr = GraphBucketManager(buckets=[N])
            # Build a fresh module for graph capture
            graph_block = PairformerBlockCute(
                c_z=c_z, c_hidden_mul=c_hidden, c_hidden_pair_att=32, no_heads_pair=4,
                transition_type="swiglu", transition_n=4, pair_dropout=0.0,
                fuse_projection_weights=False, inf=1e9,
                use_fa4_triangle_attention=True, use_fast_triangle_multiplication=True,
                use_cutedsl_triangle_multiplication=True,
                use_fp8_pair_transition=use_fp8,
                use_cueq_triangle_multiplication=use_cueq,
            ).to(device).eval()
            # Capture
            mgr.capture_for_pairformer_block(N, graph_block, c_z=c_z, dtype=dtype, warmup_iters=3)
            # Benchmark replay
            z_static = torch.randn(1, N, N, c_z, device=device, dtype=dtype)
            pm_static = torch.ones(1, N, N, device=device, dtype=dtype)
            replay_ms = mgr.bench_replay(N, iters=10, z=z_static, pair_mask=pm_static)
            results["graph_bucket"] = {
                "mean_ms": replay_ms, "std_ms": 0.0,
                "peak_memory_mb": results["fast_tmu"]["peak_memory_mb"],
            }
            variant_names["graph_bucket"] = "+ GraphBucket (replay)"
            su = _speedup("graph_bucket")
            print(f"  Replay: {replay_ms:.2f} ms" + (f"  Speedup: {su:.2f}x" if su else ""))
        except Exception as e:
            print(f"  [warn] Graph bucket failed: {e}")
            import traceback; traceback.print_exc()
    
    # Summary table (variant_names already defined above)
    print(f"\n{'='*80}")
    print("Summary")
    print(f"{'='*80}")
    print(f"{'Variant':<30} {'Time (ms)':<18} {'Speedup':<12} {'Memory (MB)':<12}")
    print(f"{'-'*80}")
    
    baseline_rt = results.get("baseline", {}).get("mean_ms", None)
    for name, label in variant_names.items():
        r = results.get(name)
        if r is None:
            print(f"{label:<30} {'OOM':>18}")
            continue
        speedup = f"{baseline_rt/r['mean_ms']:.2f}x" if baseline_rt else "N/A"
        print(f"{label:<30} {r['mean_ms']:>7.2f} ± {r['std_ms']:<7.2f} "
              f"{speedup:>12}    {r['peak_memory_mb']:>8.1f}")
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-lengths", type=str, default="128,256,384",
                        help="Comma-separated sequence lengths to test")
    parser.add_argument("--batch", type=int, default=2, help="Batch size")
    parser.add_argument("--c-z", type=int, default=128, help="Pair channel dimension")
    parser.add_argument("--c-hidden", type=int, default=256, 
                        help="Hidden dimension")
    parser.add_argument("--sketch-rank", type=int, default=128,
                        help="CountSketch rank (default=128)")
    parser.add_argument("--nystrom", action="store_true",
                        help="Use spatial Nyström sampling instead of CountSketch")
    parser.add_argument("--sampling-divisor", type=int, default=3,
                        help="Nyström sampling divisor (M = ceil(N/div), default=3)")
    parser.add_argument("--fp8", action="store_true",
                        help="Enable FP8 for transition (feed-forward) GEMMs")
    parser.add_argument("--cueq", action="store_true",
                        help="Use cuEquivariance exact fused TMU backend")
    parser.add_argument("--graph-buckets", action="store_true",
                        help="Enable CUDA Graph bucketing (capture+replay)")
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
    print(f"FP8 Transition: {'ON' if args.fp8 else 'OFF'}")
    print(f"cuEquivariance: {'ON' if args.cueq else 'OFF'}")
    print(f"Graph Buckets: {'ON' if args.graph_buckets else 'OFF'}")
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
                sketch_rank=args.sketch_rank,
                nystrom=args.nystrom,
                sampling_divisor=args.sampling_divisor,
                use_fp8=args.fp8,
                use_cueq=args.cueq,
                use_graph_buckets=args.graph_buckets,
                device=args.device,
                dtype=dtype,
            )
            all_results.append((N, results))
        except Exception as e:
            print(f"\n  ⚠ N={N} OOM/crash — skipping ({type(e).__name__})")
            torch.cuda.empty_cache()
            import gc; gc.collect()
            all_results.append((N, {}))
    
    # Final summary across all N
    print("\n" + "="*80)
    print("Final Summary: Speedup vs Baseline")
    print("="*80)
    print(f"{'N':<10} {'FA4':<10} {'FastBMM':<10} {'+FA4':<10} {'Nys':<10} {'Nys+FA4':<10} {'SAD':<10} {'SAD+FA4':<10} {'Graph':<10}")
    print("-"*105)
    
    for N, results in all_results:
        if not results:
            print(f"{N:<10} {'(no results)':>10}")
            continue
        bl = results.get("baseline", {}).get("mean_ms", None)
        def sp(key):
            r = results.get(key)
            if r is None: return "       —"
            if bl is None: return f"{r['mean_ms']:>6.0f}ms"
            return f"{bl/r['mean_ms']:.2f}x"
        print(f"{N:<10} {sp('fa4'):>8}  {sp('fast_tmu_no_fa4'):>8}  "
              f"{sp('fast_tmu'):>8}  {sp('nystrom_hodlr_no_fa4'):>8}  "
              f"{sp('nystrom_hodlr'):>8}  {sp('sad_hodlr_no_fa4'):>8}  "
              f"{sp('sad_hodlr'):>8}  {sp('graph_bucket'):>8}")
    
    print("\nBenchmark complete!")


if __name__ == "__main__":
    main()
