"""
Microbenchmark: V2 TMU exact (CuTe BMM) vs Count-HODLR at varying N.

Usage:
    python3 bench_tmu.py

Sweeps N in [256, 512, 768, 1024, 1182, 1536, 2048] and prints timing for
  - exact CuTe BMM  (use_count_hodlr=False)
  - count-HODLR     (use_count_hodlr=True, min_tokens=0 so it always fires)

Reported time = median of WARMUP+REPS GPU kernel time via cuda events.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))                          # tests/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "main_kernels"))  # main_kernels/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))       # openfoldkernels/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..")) # openfold-3/

import torch
import time

# ── model params matching OF3 defaults ──────────────────────────────────────
C_Z       = 128    # pair embedding dim
C_HIDDEN  = 128    # actual OF3 model hidden dim
BATCH     = 1
SKETCH_R  = 128    # CountSketch rank (unused with Nystrom)
BLOCK_SZ  = 128    # HODLR diagonal block size
WARMUP    = 3
REPS      = 10
DEVICE    = "cuda"
USE_NYSTROM      = True  # spatial Nyström (False for channel CountSketch)
SAMPLING_DIVISOR = 4    # M = ceil(N/divisor)

Ns = [256, 384, 512, 640, 768, 896, 1024, 1182, 1536, 2048, 3072, 4096, 6144, 8192]

def make_tmu(use_hodlr, min_tokens=0, outgoing=True, use_nystrom=False, sampling_divisor=3):
    from triangular_multiplicative_update_v2 import TriangularMultiplicativeUpdateV2
    m = TriangularMultiplicativeUpdateV2(
        c_z=C_Z,
        c_hidden=C_HIDDEN,
        outgoing=outgoing,
        use_count_hodlr=use_hodlr,
        count_hodlr_min_tokens=min_tokens,
        sketch_rank=SKETCH_R,
        count_hodlr_block_size=BLOCK_SZ,
        use_nystrom=use_nystrom,
        sampling_divisor=sampling_divisor,
    ).to(DEVICE).to(torch.bfloat16)
    m.eval()
    return m

def timed_run(fn, z, mask):
    """Return (median_time_ms, peak_memory_MB) over REPS calls using CUDA events."""
    # warmup
    with torch.no_grad():
        for _ in range(WARMUP):
            _ = fn(z, mask)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    times = []
    peak_mem = 0
    with torch.no_grad():
        for _ in range(REPS):
            start = torch.cuda.Event(enable_timing=True)
            end   = torch.cuda.Event(enable_timing=True)
            start.record()
            _ = fn(z, mask)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))

    times.sort()
    peak_mem = torch.cuda.max_memory_allocated() / (1024 * 1024)  # MB
    return times[len(times)//2], peak_mem  # (median, peak_MB)


mode_str = f"Nyström(div={SAMPLING_DIVISOR})" if USE_NYSTROM else f"CountSketch(r={SKETCH_R})"
print(f"\n{'N':>6}  {'exact-BMM (ms)':>16}  {mode_str + ' (ms)':>22}  {'speedup':>8}  {'mem_exact':>10}  {'mem_approx':>10}  {'backend'}")
print("-" * 110)

exact_tmu = make_tmu(use_hodlr=False)
hodlr_tmu = make_tmu(use_hodlr=True, min_tokens=0, use_nystrom=USE_NYSTROM, sampling_divisor=SAMPLING_DIVISOR)

OOM_THRESHOLD_N = 4096   # beyond this, exact BMM OOMs — skip

for N in Ns:
    z    = torch.randn(BATCH, N, N, C_Z, device=DEVICE, dtype=torch.bfloat16)
    mask = torch.ones(BATCH, N, N, device=DEVICE, dtype=torch.bfloat16)
    mem_exact = float("nan"); mem_hodlr = float("nan")

    # exact BMM — skip if we know it'll OOM at large N
    if N >= OOM_THRESHOLD_N:
        t_exact = float("nan")
        print(f"{N:>6}  {'OOM':>16}  ", end="")
    else:
        t_exact, mem_exact = timed_run(exact_tmu, z, mask)
        print(f"{N:>6}  {t_exact:>16.2f}  ", end="")

    try:
        t_hodlr, mem_hodlr = timed_run(hodlr_tmu, z, mask)
        backend = hodlr_tmu.last_combine_backend
    except (MemoryError, RuntimeError):
        t_hodlr = float("nan")
        backend = "OOM"
        torch.cuda.empty_cache()

    # format memory column (MB or "—")
    def _mb(v):
        if v != v: return "       —"
        return f"{v:>7.0f}"

    if t_exact != t_exact and t_hodlr != t_hodlr:
        print(f"{'OOM':>12}  {'    —':>7}  {_mb(mem_exact)}  {_mb(mem_hodlr)}  —")
    elif t_exact != t_exact:  # NaN → OOM, HODLR survived
        print(f"{t_hodlr:>12.2f}  {'    —':>7}  {'    —':>10}  {_mb(mem_hodlr)}  {backend}")
    elif t_hodlr != t_hodlr:
        print(f"{'OOM':>12}  {'    —':>7}  {_mb(mem_exact)}  {'    —':>10}  —")
    else:
        speedup = t_exact / t_hodlr
        print(f"{t_hodlr:>12.2f}  {speedup:>7.2f}x  {_mb(mem_exact)}  {_mb(mem_hodlr)}  {backend}")

print()
