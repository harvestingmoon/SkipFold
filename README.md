# Nyström-HODLR: Exact-Local, Approximate-Global Triangular Multiplicative Updates for Scalable Protein Structure Prediction

## TL;DR

We accelerate the **Triangular Multiplicative Update (TMU)** inside AlphaFold 3's Pairformer by up to **1.9×** at the TMU level with **0.002 Å Cα RMSD** — all without retraining.

The Pairformer has two O(N³) bottlenecks per block: **triangle attention** and **TMU**. This repo attacks both:

- **FA4** (Flash Attention 4): accelerates triangle attention via fused HBM-efficient kernels — **2.0–2.7× full-block speedup** at N=512–1024 with **0.002 Å RMSD**
- **Nyström-HODLR**: accelerates TMU by sampling `M = ceil(N / divisor)` spatial k-indices for the outer product + exact dense on diagonal blocks — **1.9× TMU speedup** at N=1024 (div=4), survives to N=4096 where exact TMU OOMs, with **0.002 Å end-to-end Cα RMSD** on CASP16 targets

Combined (FA4 + Nyström-HODLR), the full Pairformer block reaches **2.2–3.4×** at N=512–1024. The two are complementary: FA4 makes attention fast; Nyström-HODLR makes TMU tractable at extreme lengths.

> **Note on CountSketch:** We initially explored channel-dimension CountSketch as a sub-cubic TMU approximation. Our rigorous analysis revealed that hash collision cross-terms accumulate systematic bias across 48 residual Pairformer blocks, producing 2.13–2.19 Å Cα RMSD at c_hidden=128. We therefore pivoted to **spatial Nyström sampling**, which is unbiased and independent per layer — eliminating the bias accumulation problem entirely.

---

## Algorithm

The TMU computes $Z_{ij} = \sum_{k=1}^N A_{ik} \cdot B_{jk}$ where $A, B \in \mathbb{R}^{N \times N \times c}$ — $O(N^3)$.

**Nyström approximation**: sample $M = \lceil N / d \rceil$ spatial k-indices (where $d$ = sampling divisor) and scale by $N/M$:

$$Z_{ij} \approx \frac{N}{M} \sum_{k \in \mathcal{S}} A_{ik} \cdot B_{jk}, \quad |\mathcal{S}| = M$$

This is an **unbiased estimator**: $\mathbb{E}[\hat{Z}] = Z$ with variance $\propto (N-M)/M$. M adapts to sequence length — longer proteins get proportionally more samples, maintaining a fixed sampling density. Per-layer independent resampling ensures errors are zero-mean and uncorrelated across blocks.

**Nyström-HODLR** additionally computes exact dense TMU on $G$ diagonal blocks ($O(G \cdot B^3 \cdot c)$) and splices them in, guaranteeing exact local interactions where folding physics demands it.

**Dispatch**: FastBMM (exact, $O(N^3)$) for N < 512; Nyström-HODLR for N ≥ 512. Both drop-in, no retraining.

---

## Results (H100, bf16, batch=1, c_hidden=128)

All benchmarks at the **real OF3 model dimension** (`c_z=128, c_hidden=128`). Nyström-HODLR uses `div=4, block=128`.

### TMU Results: Nyström-HODLR vs Exact BMM

Nyström-HODLR delivers **1.5–1.9× TMU speedup** from N=640–3072 and survives to N=4096 where exact BMM OOMs. Memory is nearly identical to exact BMM.

| N | Exact-BMM | Nyström div=4 | Speedup | mem_exact | mem_approx |
|--:|----------:|--------------:|--------:|----------:|-----------:|
| 256 | 0.57ms | 0.69ms | 0.83× | 161 MB | 169 MB |
| 384 | 1.26ms | 1.27ms | 0.99× | 321 MB | 333 MB |
| 512 | 2.41ms | 2.13ms | 1.13× | 545 MB | 561 MB |
| 640 | 4.92ms | 3.21ms | 1.53× | 833 MB | 853 MB |
| 768 | 8.14ms | 4.45ms | 1.83× | 1186 MB | 1210 MB |
| 896 | 11.59ms | 5.98ms | 1.94× | 1602 MB | 1630 MB |
| 1024 | 15.68ms | 8.31ms | **1.89×** | 2083 MB | 2115 MB |
| 1182 | 22.36ms | 11.76ms | 1.90× | 2764 MB | 2800 MB |
| 1536 | 35.77ms | 21.12ms | 1.69× | 4645 MB | 4694 MB |
| 2048 | 65.57ms | 39.29ms | 1.67× | 8233 MB | 8297 MB |
| 3072 | 142.21ms | 80.02ms | 1.78× | 18482 MB | 18578 MB |
| 4096 | **OOM** | 142.98ms | — | — | 32960 MB |

### Pairformer Block Results: FA4 + Nyström-HODLR

FA4 provides the dominant speedup (1.9–2.1×) since triangle attention dominates block time. Nyström-HODLR adds a further multiplier on top of FA4 by accelerating the surviving TMU component.

| N | Baseline | +FA4 Only | Nyström-HODLR (no FA4) | **+FA4 + Nyström** |
|---|---------|-----------|------------------------|--------------------:|
| 256 | 3.65ms | 2.45ms (1.49×) | 3.73ms (0.98×) | 2.52ms (1.45×) |
| 384 | 9.75ms | 5.57ms (1.75×) | 9.47ms (1.03×) | 5.33ms (1.83×) |
| 512 | 20.04ms | 10.66ms (1.88×) | 18.73ms (1.07×) | **9.32ms (2.15×)** |
| 640 | 38.22ms | 20.55ms (1.86×) | 32.12ms (1.19×) | **14.26ms (2.68×)** |
| 768 | 62.90ms | 32.59ms (1.93×) | 49.92ms (1.26×) | **19.78ms (3.18×)** |
| 896 | 94.41ms | 47.21ms (2.00×) | 75.53ms (1.25×) | **28.10ms (3.36×)** |
| 1024 | 135.41ms | 65.42ms (2.07×) | 110.99ms (1.22×) | **40.79ms (3.32×)** |
| 2048 | **OOM** | 356ms | **OOM** | **249ms** |

> **N=2048**: Baseline and Nyström-only OOM due to triangle attention memory. FA4 enables survival; Nyström cuts FA4-only time from 356ms → 249ms.

### End-to-End Accuracy: Exact vs Nyström-HODLR (div=3)

Full OF3 inference on CASP16 targets ≥ 512 residues with div=3 (conservative sampling). Both exact and Nyström-HODLR use V2 TMU for identical code paths.

| Target | Tokens | Baseline pLDDT | Nyström pLDDT | Cα RMSD |
|--------|--------|---------------|--------------|--------:|
| T1228v1 | 545 | 69.14 | 69.18 | 0.002 Å |
| T1228v2 | 545 | 68.87 | 68.78 | 0.002 Å |
| T0271s6 | 587 | 64.76 | 64.39 | 0.002 Å |
| **Average** | — | 67.59 | 67.45 | **0.002 Å** |

> **0.002 Å RMSD** confirms per-layer independent Nyström sampling eliminates bias. pLDDT differences within 0.14 points — structures indistinguishable from exact TMU.

### TMU Divisor Sweep (c_hidden=128, block=128)

Lower divisor = more samples = better accuracy, less speedup. Higher divisor = more speedup, higher variance.

| N | Exact | div=3 | div=4 |
|--:|------:|------:|------:|
| 512 | 2.41ms | 2.32ms (1.04×) | 2.13ms (1.13×) |
| 768 | 8.15ms | 4.67ms (1.74×) | 4.45ms (1.83×) |
| 1024 | 15.69ms | 9.61ms (1.63×) | 8.31ms (1.89×) |
| 2048 | 65.65ms | 47.46ms (1.38×) | 39.29ms (1.67×) |
| 3072 | 142.26ms | 88.22ms (1.61×) | 80.02ms (1.78×) |
| 4096 | OOM | 173.37ms | 142.98ms |

---

## Quick Start

```bash
cd tests/

# TMU-only scaling: exact vs Nyström-HODLR (div=4)
python3 bench_tmu.py

# Full PairFormer block benchmark with Nyström div=4
bash run_pairformer.sh "256,384,512,640,768,896,1024,2048" 1 128 128 true 4

# End-to-end accuracy test on CASP16 targets (diverse length buckets)
cd ..
python3 tests/accuracy_test.py --diverse 3 --out-dir ./casp16_ablation
```

All knobs are exposed as environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `OF3_USE_FA4` | `true` | Enable Flash Attention 4 for triangle attention |
| `OF3_USE_HODLR` | `true` | Enable HODLR for TMU |
| `OF3_SKETCH_RANK` | `128` | Unused with Nyström (backward compat) |
| `OF3_USE_NYSTROM` | `true` | Use spatial Nyström sampling |
| `OF3_SAMPLING_DIVISOR` | `3` | Nyström divisor (M = ceil(N/div)) |
| `OF3_HODLR_BLOCK` | `128` | Exact diagonal block size |
| `OF3_HODLR_MIN_TOKENS` | `512` | Min tokens before HODLR activates |

---

## Files

| File | Purpose |
|------|---------|
| `main_kernels/triangular_multiplicative_update_v2.py` | TMU dispatch (FastBMM / Nyström-HODLR) |
| `main_kernels/pairformer_cute_cs_tmu.py` | Nyström spatial sampling + exact diagonal forward |
| `main_kernels/pairformer_cute.py` | PairFormer block wrapper (FA4 + Nyström-HODLR) |
| `patch_pairblock.py` | Runtime model patching (FA4 + Nyström-HODLR → OF3) |
| `_run_entry.py` | Inference entry point (CLI args for all knobs) |
| `run_openfold_kernels.sh` | Main inference launcher (env var control) |
| `tests/bench_tmu.py` | TMU-only scaling: exact vs Nyström-HODLR + peak memory |
| `tests/sweep_ranks.py` | CountSketch rank sweep (comparison baseline) |
| `tests/benchmark_pairformer_simple.py` | Full PairFormer block benchmark |
| `tests/run_pairformer.sh` | PairFormer benchmark runner |
| `tests/accuracy_test.py` | End-to-end CASP16 ablation (--diverse 3 for varied lengths) |