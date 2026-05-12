#!/usr/bin/env python3
"""
Sweep Count-HODLR over sketch seeds: measure TMU output variability.

Tests whether different CountSketch seeds produce different TMU outputs.
This is important for the "no retraining" claim — if seed variance is large,
the approximation is unreliable.

Usage:
    python3 sweep_seeds.py [--rank 32] [--N 2048]
"""
import sys, os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "main_kernels"))
sys.path.insert(0, os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", ".."))

import torch
import gc

C_Z = 128
C_HIDDEN = 128
BATCH = 1
SKETCH_R = 32
BLOCK_SZ = 128
MIN_TOKENS = 0
N = 2048
DEVICE = "cuda"

from triangular_multiplicative_update_v2 import TriangularMultiplicativeUpdateV2

# Build exact reference
exact = TriangularMultiplicativeUpdateV2(
    c_z=C_Z, c_hidden=C_HIDDEN, outgoing=True,
    use_count_hodlr=False,
).to(DEVICE).to(torch.bfloat16).eval()

z = torch.randn(BATCH, N, N, C_Z, device=DEVICE, dtype=torch.bfloat16)
mask = torch.ones(BATCH, N, N, device=DEVICE, dtype=torch.bfloat16)

with torch.no_grad():
    exact_out = exact(z, mask)

print(f"\nSeed stability: N={N}, r={SKETCH_R}, block={BLOCK_SZ}")
print(f"{'seed':>6}  {'rel_err_vs_exact':>18}  {'output_norm':>14}  {'time (ms)':>10}")
print("-" * 52)

for seed in range(0, 30, 3):  # 10 seeds: 0, 3, 6, ..., 27
    hodlr = TriangularMultiplicativeUpdateV2(
        c_z=C_Z, c_hidden=C_HIDDEN, outgoing=True,
        use_count_hodlr=True, count_hodlr_min_tokens=MIN_TOKENS,
        sketch_rank=SKETCH_R, count_hodlr_block_size=BLOCK_SZ,
        sketch_seed=seed,
    ).to(DEVICE).to(torch.bfloat16).eval()

    # Time it
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.no_grad():
        start.record()
        out = hodlr(z, mask)
        end.record()
    torch.cuda.synchronize()
    t = start.elapsed_time(end)

    rel_err = torch.linalg.norm(out - exact_out) / torch.linalg.norm(exact_out)
    out_norm = torch.linalg.norm(out).item()

    print(f"{seed:>6}  {rel_err:>18.6f}  {out_norm:>14.4f}  {t:>8.2f}")

    del hodlr, out
    gc.collect()

print()
