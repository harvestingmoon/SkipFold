"""
Microbenchmark: V2 TMU exact vs Nyström vs SAD-HODLR at varying N.

Usage:
    python3 bench_tmu.py

Sweeps N in [256 .. 8192] and prints timing for:
  - exact CuTe BMM
  - Nyström / Count-HODLR (configurable)
  - SAD-HODLR (shifted anchor-dilated, deterministic)

Reported time = median of WARMUP+REPS GPU kernel time via cuda events.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "main_kernels"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import torch
import time

# ── model params matching OF3 defaults ──────────────────────────────────────
C_Z       = 128
C_HIDDEN  = 128
BATCH     = 1
SKETCH_R  = 128
BLOCK_SZ  = 128
WARMUP    = 3
REPS      = 10
DEVICE    = "cuda"

# ── Approximation config ────────────────────────────────────────────────────
USE_NYSTROM      = True   # True=Nyström, False=CountSketch channel HODLR
SAMPLING_DIVISOR = 5      # M = ceil(N/divisor) for Nyström
USE_SAD_HODLR    = True   # also benchmark SAD-HODLR
SAD_DILATION     = 4      # stride period
SAD_ANCHOR_WIDTH = 16     # boundary anchors per chain

Ns = [256, 384, 512, 640, 768, 896, 1024, 1182, 1536, 2048, 3072, 4096, 6144, 8192]

def make_tmu(use_hodlr, min_tokens=0, outgoing=True,
             use_nystrom=False, sampling_divisor=3,
             use_sad=False, sad_dilation=4, sad_anchor=16,
             layer_idx=24):  # 24 = refinement range for SAD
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
        use_sad_hodlr=use_sad,
        sad_dilation=sad_dilation,
        sad_anchor_width=sad_anchor,
        layer_idx=layer_idx,
        total_tmu_layers=0,  # standalone mode — always use SAD if eligible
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
sad_str  = f"SAD-HODLR(d={SAD_DILATION})" if USE_SAD_HODLR else ""
print(f"\n{'N':>6}  {'exact-BMM (ms)':>16}  {mode_str + ' (ms)':>22}  "
      + (f"{sad_str + ' (ms)':>22}  " if USE_SAD_HODLR else "")
      + f"{'speedup(Nys)':>10}  {'speedup(SAD)':>10}  {'mem_ex':>8}  {'mem_ny':>8}  {'mem_sd':>8}")
print("-" * 130)

exact_tmu = make_tmu(use_hodlr=False)
hodlr_tmu = make_tmu(use_hodlr=True, min_tokens=0, use_nystrom=USE_NYSTROM, sampling_divisor=SAMPLING_DIVISOR)
sad_tmu   = make_tmu(use_hodlr=True, min_tokens=0, use_sad=True,
                     sad_dilation=SAD_DILATION, sad_anchor=SAD_ANCHOR_WIDTH,
                     layer_idx=24) if USE_SAD_HODLR else None

OOM_THRESHOLD_N = 4096

for N in Ns:
    z    = torch.randn(BATCH, N, N, C_Z, device=DEVICE, dtype=torch.bfloat16)
    mask = torch.ones(BATCH, N, N, device=DEVICE, dtype=torch.bfloat16)

    # exact BMM
    if N >= OOM_THRESHOLD_N:
        t_exact = float("nan"); mem_exact = float("nan")
        print(f"{N:>6}  {'OOM':>16}  ", end="")
    else:
        t_exact, mem_exact = timed_run(exact_tmu, z, mask)
        print(f"{N:>6}  {t_exact:>16.2f}  ", end="")

    # Nyström / Count-HODLR
    try:
        t_hodlr, mem_hodlr = timed_run(hodlr_tmu, z, mask)
        backend = hodlr_tmu.last_combine_backend
    except (MemoryError, RuntimeError):
        t_hodlr = float("nan"); mem_hodlr = float("nan"); backend = "OOM"
        torch.cuda.empty_cache()
    print(f"{t_hodlr:>12.2f} ms  ", end="")

    # SAD-HODLR
    t_sad = float("nan"); mem_sad = float("nan"); sad_backend = "N/A"
    if sad_tmu is not None:
        try:
            t_sad, mem_sad = timed_run(sad_tmu, z, mask)
            sad_backend = sad_tmu.last_combine_backend
        except (MemoryError, RuntimeError):
            sad_backend = "OOM"
            torch.cuda.empty_cache()
        print(f"{t_sad:>12.2f} ms  ", end="")

    def _mb(v):
        if v != v: return "      —"
        return f"{v:>6.0f}"

    su_ny = f"{t_exact/t_hodlr:>9.2f}x" if (t_exact==t_exact and t_hodlr==t_hodlr and t_hodlr>0) else "       —"
    su_sd = f"{t_exact/t_sad:>9.2f}x" if (t_exact==t_exact and t_sad==t_sad and t_sad>0) else "       —"
    print(f"  {su_ny}  {su_sd}  {_mb(mem_exact)}  {_mb(mem_hodlr)}  {_mb(mem_sad)}")
    torch.cuda.empty_cache()
