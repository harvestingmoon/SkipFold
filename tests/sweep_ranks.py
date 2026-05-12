#!/usr/bin/env python3
"""
Sweep Count-HODLR over sketch ranks: timing + memory + OOM crossover.

Usage:
    python3 sweep_ranks.py

Outputs a CSV-format table suitable for pasting into README or papers.

Config: c_z=128, c_hidden=128, block=128, min_tokens=0, H100 bf16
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
BLOCK_SZ = 128
MIN_TOKENS = 0  # always activate HODLR
WARMUP = 3
REPS = 10
DEVICE = "cuda"

Ns = [256, 384, 512, 640, 768, 896, 1024, 1182, 1536, 2048, 3072, 4096, 6144]
RANKS = [32, 48, 64, 96]

from triangular_multiplicative_update_v2 import TriangularMultiplicativeUpdateV2

def make_tmu(rank, min_tokens=0):
    m = TriangularMultiplicativeUpdateV2(
        c_z=C_Z, c_hidden=C_HIDDEN, outgoing=True,
        use_count_hodlr=True, count_hodlr_min_tokens=min_tokens,
        sketch_rank=rank, count_hodlr_block_size=BLOCK_SZ,
    ).to(DEVICE).to(torch.bfloat16).eval()
    return m

def timed_run(fn, z, mask):
    with torch.no_grad():
        for _ in range(WARMUP):
            _ = fn(z, mask)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    times = []
    with torch.no_grad():
        for _ in range(REPS):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _ = fn(z, mask)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))

    times.sort()
    peak_mem = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return times[len(times)//2], peak_mem

# Build TMU instances for each rank
models = {}
for r in RANKS:
    models[r] = make_tmu(r, MIN_TOKENS)

# Header
rank_headers = "  ".join([f"{'r=' + str(r):>22}" for r in RANKS])
print(f"{'N':>6}  {'exact':>16}  {'mem_ex':>8}  {rank_headers}")
print("-" * (26 + 25 * len(RANKS)))

for N in Ns:
    z = torch.randn(BATCH, N, N, C_Z, device=DEVICE, dtype=torch.bfloat16)
    mask = torch.ones(BATCH, N, N, device=DEVICE, dtype=torch.bfloat16)

    # Exact BMM (skip if OOM)
    row = f"{N:>6}  "
    if N < 4096:
        try:
            t_ex, m_ex = timed_run(make_tmu(128, 999999), z, mask)  # force exact
            row += f"{t_ex:>8.2f} ms  {m_ex:>5.0f} MB"
        except (MemoryError, RuntimeError):
            torch.cuda.empty_cache()
            row += f"{'OOM':>8}  {'  —':>5}"
    else:
        row += f"{'OOM':>8}  {'  —':>5}"

    for r in RANKS:
        try:
            t, m = timed_run(models[r], z, mask)
            row += f"  {t:>8.2f} ms {m:>4.0f} MB"
        except (MemoryError, RuntimeError):
            torch.cuda.empty_cache()
            row += f"  {'OOM':>8}  {'  —':>5}"

    print(row)
    gc.collect()
    torch.cuda.empty_cache()

print()
