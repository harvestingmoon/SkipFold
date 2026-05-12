# Count-HODLR: Exact-Local, Approximate-Global Triangular Multiplicative Updates for Scalable Protein Structure Prediction

## TL;DR

We accelerate the **Triangular Multiplicative Update (TMU)** inside AlphaFold 3's Pairformer by up to **2.07×** at the TMU level, and enable inference at sequence lengths where exact TMU OOMs — all without retraining.

The Pairformer has two O(N³) bottlenecks per block: **triangle attention** and **TMU**. This repo attacks both:

- **FA4** (Flash Attention 4): accelerates triangle attention via fused HBM-efficient kernels — **2.0–2.7× full-block speedup** at N=512–1024. This is the dominant wall-clock win at `c_hidden=128` (the real OF3 model dimension).
- **Count-HODLR**: accelerates TMU via weight-first CountSketch on off-diagonal blocks + exact dense on diagonal blocks — **2.07× TMU-only speedup** at N=2048 (`r=32`), and survives to N=6144 where exact TMU OOMs at N=4096.

Combined (FA4 + Count-HODLR), the full Pairformer block reaches **2.4–3.8×** at N=512–1024 at the model's actual `c_hidden=128`. The two are complementary: FA4 makes attention fast; Count-HODLR makes TMU tractable at extreme lengths.

Short sequences (N < 512): exact dense `torch.bmm`. Long sequences (N ≥ 512): Count-HODLR activates. Both drop-in — no retraining required.

---

## Algorithm

The TMU computes $Z_{ij} = \sum_k A_{ik} \cdot B_{jk}$ where $A = Z W_A^\top$, $B = Z W_B^\top$ — $O(N^3)$. 

**Key trick**: we sketch the tiny weight matrix $W_A \in \mathbb{R}^{c \times d}$ first, not the data tensor $A \in \mathbb{R}^{N \times N \times c}$. Since $\text{CountSketch}(Z W_A^\top) = Z \cdot \text{CountSketch}(W_A)^\top$ by linearity, we hash $256 \times 128$ weights into $r=128$ bins (negligible cost), then project $Z$ directly into sketch space and compute the TMU via `torch.bmm` at $O(N^2 r d + N^3 r)$.

**Count-HODLR** additionally computes exact dense TMU on $G$ diagonal blocks ($$O(G B^3 c)$$) and splices them in, guaranteeing exact local interactions where folding physics demand it. Off-diagonal blocks remain sketched with bounded error $\propto 1/\sqrt{r}$.

**Dispatch**: FastBMM (exact, $$O(N^3)$$) for N < 512; Count-HODLR (exact diag + sketched) for N ≥ 512. Both drop-in, no retraining.

---

## Results (H100, bf16, batch=1, c_hidden=128)

All benchmarks at the **real OF3 model dimension** (`c_z=128, c_hidden=128`). Count-HODLR uses `r=32, block=128`.

### TMU Results: Count-HODLR vs Exact BMM

Count-HODLR delivers **2× speedup** on the TMU operation from N=512–3072, and runs at N=6144 where exact BMM OOMs at N=4096. The speedup is isolated to the TMU operation only — a ~2× TMU win translates to ~10–15% of the full Pairformer block (since triangle attention dominates at this `c_hidden`). Memory is nearly identical to exact BMM (the sketch output occupies the same space as the dense output).

| N | Exact-BMM | HODLR r=32 | Speedup | mem_exact | mem_hodlr |
|--:|----------:|-----------:|--------:|----------:|----------:|
| 256 | 0.57ms | 0.65ms | 0.88× | 161 MB | 161 MB |
| 384 | 1.27ms | 1.24ms | 1.02× | 321 MB | 321 MB |
| 512 | 2.39ms | 2.00ms | 1.20× | 545 MB | 545 MB |
| 640 | 4.92ms | 2.97ms | 1.66× | 833 MB | 833 MB |
| 768 | 8.15ms | 4.35ms | 1.87× | 1186 MB | 1186 MB |
| 896 | 11.56ms | 6.17ms | 1.87× | 1602 MB | 1602 MB |
| 1024 | 15.73ms | 8.13ms | 1.94× | 2082 MB | 2082 MB |
| 1182 | 22.37ms | 11.11ms | 2.01× | 2764 MB | 2764 MB |
| 1536 | 35.83ms | 17.79ms | 2.01× | 4645 MB | 4645 MB |
| 2048 | 65.67ms | 31.12ms | **2.11×** | 8233 MB | 8233 MB |
| 3072 | 142.52ms | 70.28ms | 2.03× | 18483 MB | 18483 MB |
| 4096 | **OOM** | 125.42ms | — | — | 32833 MB |
| 6144 | **OOM** | 286.85ms | — | — | 73833 MB |

### TMU Sketch Rank Sweep (c_hidden=128, block=128, min_tokens=0)

Lower rank = more speedup, less approximation capacity. Memory is rank-invariant (the sketch output replaces the dense output in-place).

| N | r=32 | r=48 | r=64 | r=96 |
|--:|-----:|-----:|-----:|-----:|
| 256 | 0.65ms | 0.67ms | 0.70ms | 0.76ms |
| 512 | 2.00ms | 2.11ms | 2.32ms | 2.60ms |
| 768 | 4.35ms | 5.09ms | 5.84ms | 7.23ms |
| 1024 | 8.13ms | 9.21ms | 10.41ms | 13.11ms |
| 2048 | 31.12ms | 35.96ms | 40.91ms | 52.43ms |
| 3072 | 70.28ms | 80.80ms | 92.86ms | 119.84ms |
| 4096 | 125.42ms | 146.22ms | 168.14ms | 214.76ms |
| 6144 | 286.85ms | 337.83ms | 386.12ms | 501.30ms |

### Pairformer Block Results: FA4 + Count-HODLR

At the full Pairformer block level, FA4 provides the dominant speedup (2–2.7×) since triangle attention is ~70% of block time. Count-HODLR adds an additional **1.10–1.41× multiplier** on top of FA4 by accelerating the remaining TMU portion.

| N | Baseline | +FA4 Only | +Count-HODLR (no FA4) | **+Count-HODLR + FA4** |
|---|---------|-----------|----------------------|------------------------:|
| 256 | 3.80ms | 2.31ms (1.64×) | 4.57ms (0.83×) | 3.27ms (1.16×) |
| 384 | 9.85ms | 4.90ms (2.01×) | 9.83ms (1.00×) | 4.88ms (2.02×) |
| 512 | 20.04ms | 9.08ms (2.21×) | 19.30ms (1.04×) | **8.35ms (2.40×)** |
| 640 | 38.22ms | 16.76ms (2.28×) | 34.42ms (1.11×) | **12.99ms (2.94×)** |
| 768 | 62.90ms | 26.00ms (2.42×) | 55.29ms (1.14×) | **18.54ms (3.39×)** |
| 896 | 94.41ms | 36.98ms (2.55×) | 83.99ms (1.12×) | **26.48ms (3.57×)** |
| 1024 | 135.41ms | 50.77ms (2.67×) | 120.57ms (1.12×) | **35.87ms (3.77×)** |
| 2048 | **OOM** | 230.90ms | **OOM** | **162.20ms (1.42× vs FA4)** |

> **N=2048**: Baseline and Count-HODLR (no FA4) OOM because triangle attention allocates ~64 GB at this size. FA4's fused memory-efficient kernels keep attention alive, and Count-HODLR adds a further **1.42×** by accelerating the surviving TMU component. The two work in concert: FA4 prevents OOM, Count-HODLR makes it fast.
---

## Quick Start

```bash
cd tests/

# TMU-only scaling: exact vs Count-HODLR (includes OOM skip + peak memory)
python3 bench_tmu.py

# Sketch rank sweep: 32/48/64/96 across N=256..6144
python3 sweep_ranks.py

# Full PairFormer block benchmark (c_hidden=128, r=32)
bash run_pairformer.sh "256,384,512,640,768,896,1024" 1 128
```
To run long sequences, we have provided some examples inside `long_sequences/`

```bash
OF3_USE_HODLR=true  OF3_SKETCH_RANK=32 bash run_openfold_kernels.sh long_sequences/query_pcna_hexamer.json
OF3_USE_HODLR=true  OF3_SKETCH_RANK=32 OF3_HODLR_MIN_TOKENS=0 bash run_openfold_kernels.sh long_sequences/query_pcna_15mer.json
```

All knobs are exposed as environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `OF3_USE_FA4` | `true` | Enable Flash Attention 4 for triangle attention |
| `OF3_USE_HODLR` | `true` | Enable Count-HODLR for TMU |
| `OF3_SKETCH_RANK` | `64` | CountSketch rank (32=fastest, 96=safest) |
| `OF3_HODLR_BLOCK` | `128` | Exact diagonal block size |
| `OF3_HODLR_MIN_TOKENS` | `512` | Min tokens before HODLR activates |

---

## Files

| File | Purpose |
|------|---------|
| `main_kernels/triangular_multiplicative_update_v2.py` | TMU dispatch (FastBMM / Count-HODLR) |
| `main_kernels/pairformer_cute_cs_tmu.py` | Weight-first CountSketch + Count-HODLR forward |
| `main_kernels/pairformer_cute.py` | PairFormer block wrapper (FA4 + Count-HODLR) |
| `patch_pairblock.py` | Runtime model patching (applies FA4 + Count-HODLR to OF3) |
| `_run_entry.py` | Inference entry point (accepts all knobs as CLI args) |
| `run_openfold_kernels.sh` | Main inference launcher (env var control) |
| `tests/bench_tmu.py` | TMU-only scaling: exact vs HODLR + peak memory + OOM skip |
| `tests/sweep_ranks.py` | Sketch rank sweep: 32/48/64/96 across all N |
| `tests/benchmark_pairformer_simple.py` | Full PairFormer block benchmark |
| `tests/run_pairformer.sh` | PairFormer benchmark runner |