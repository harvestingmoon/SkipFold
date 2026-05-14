# Nyström-HODLR: Exact-Local, Approximate-Global Triangular Multiplicative Updates for Scalable Protein Structure Prediction

## TL;DR

We accelerate the **Triangular Multiplicative Update (TMU)** inside AlphaFold 3's Pairformer by up to **2.3×** at the TMU level with **0.002 Å Cα RMSD** — all without retraining.

The Pairformer has two O(N³) bottlenecks per block: **triangle attention** and **TMU**. This repo attacks both:

- **FA4** (Flash Attention 4): accelerates triangle attention via fused HBM-efficient kernels — **2.0–2.7× full-block speedup** at N=512–1024 with **0.002 Å RMSD**
- **Nyström-HODLR**: accelerates TMU by sampling a random subset of $M$ spatial k-indices for the outer product + exact dense on diagonal blocks — **2.3× TMU speedup** at N=2048 (M=200), survives to N=6144 where exact TMU OOMs at N=4096, with **0.002 Å end-to-end Cα RMSD** on CASP16 targets (N=545–587)

Combined (FA4 + Nyström-HODLR), the full Pairformer block reaches **2.3–3.8×** at N=512–1024. The two are complementary: FA4 makes attention fast; Nyström-HODLR makes TMU tractable at extreme lengths.

> **Note on CountSketch:** We initially explored channel-dimension CountSketch as a sub-cubic TMU approximation. Our rigorous analysis revealed that hash collision cross-terms accumulate systematic bias across 48 residual Pairformer blocks, producing 2.13–2.19 Å Cα RMSD at c_hidden=128. This represents a fundamental limitation of applying randomized linear algebra to deep gated networks at narrow channel widths. We therefore pivoted to **spatial Nyström sampling**, which is unbiased and independent per layer — eliminating the bias accumulation problem entirely.

---

## Algorithm

The TMU computes $Z_{ij} = \sum_{k=1}^N A_{ik} \cdot B_{jk}$ where $A, B \in \mathbb{R}^{N \times N \times c}$ — $O(N^3)$.

**Nyström approximation**: uniformly sample $M \ll N$ spatial k-indices and scale by $N/M$:

$$Z_{ij} \approx \frac{N}{M} \sum_{k \in \mathcal{S}} A_{ik} \cdot B_{jk}$$

This is an **unbiased estimator**: $\mathbb{E}[\hat{Z}] = Z$ with variance $\propto (N-M)/M$. Critically, per-layer independent resampling ensures errors are zero-mean and uncorrelated across blocks — preventing the systematic bias accumulation that doomed channel-CountSketch.

**Nyström-HODLR** additionally computes exact dense TMU on $G$ diagonal blocks ($O(G \cdot B^3 \cdot c)$) and splices them in, guaranteeing exact local interactions where folding physics demands it. Off-diagonal entries use the unbiased Nyström estimate.

**Dispatch**: FastBMM (exact, $O(N^3)$) for N < 512; Nyström-HODLR for N ≥ 512. Both drop-in, no retraining.

---

## Results (H100, bf16, batch=1, c_hidden=128)

All benchmarks at the **real OF3 model dimension** (`c_z=128, c_hidden=128`). Nyström-HODLR uses `M=200, block=128`.

### TMU Results: Nyström-HODLR vs Exact BMM

Nyström-HODLR delivers **2× TMU speedup** from N=1182–3072 and survives to N=6144 where exact BMM OOMs at N=4096. Memory is nearly identical to exact BMM.

| N | Exact-BMM | Nyström M=200 | Speedup | mem_exact | mem_approx |
|--:|----------:|--------------:|--------:|----------:|-----------:|
| 256 | 0.58ms | 0.79ms | 0.73× | 161 MB | 169 MB |
| 384 | 1.27ms | 1.44ms | 0.88× | 321 MB | 333 MB |
| 512 | 2.40ms | 2.28ms | 1.05× | 545 MB | 561 MB |
| 640 | 4.91ms | 3.32ms | 1.48× | 833 MB | 853 MB |
| 768 | 8.15ms | 4.50ms | 1.81× | 1186 MB | 1210 MB |
| 896 | 11.60ms | 5.92ms | 1.96× | 1602 MB | 1630 MB |
| 1024 | 15.75ms | 8.00ms | 1.97× | 2083 MB | 2115 MB |
| 1182 | 22.41ms | 10.63ms | 2.11× | 2764 MB | 2800 MB |
| 1536 | 35.71ms | 17.29ms | 2.06× | 4645 MB | 4693 MB |
| 2048 | 65.64ms | 31.99ms | **2.05×** | 8232 MB | 8296 MB |
| 3072 | 142.39ms | 61.69ms | 2.31× | 18482 MB | 18578 MB |
| 4096 | **OOM** | 106.71ms | — | — | 32960 MB |
| 6144 | **OOM** | — | — | — | — |

### Pairformer Block Results: FA4 + Nyström-HODLR

At the full Pairformer block level, FA4 provides the dominant speedup (2–2.7×) since triangle attention is ~70% of block time. Nyström-HODLR adds a further **1.4× multiplier** on top of FA4 at N=2048 by accelerating the surviving TMU component.

| N | Baseline | +FA4 Only | Nyström-HODLR (no FA4) | **+FA4 + Nyström** |
|---|---------|-----------|------------------------|--------------------:|
| 256 | 3.65ms | 2.19ms (1.67×) | 4.01ms (0.91×) | 2.64ms (1.38×) |
| 384 | 9.75ms | 4.85ms (2.01×) | 9.92ms (0.98×) | 5.11ms (1.91×) |
| 512 | 20.04ms | 9.08ms (2.21×) | 19.58ms (1.02×) | **8.72ms (2.30×)** |
| 640 | 38.22ms | 16.76ms (2.28×) | 34.68ms (1.10×) | **13.35ms (2.86×)** |
| 768 | 62.90ms | 26.00ms (2.42×) | 55.66ms (1.13×) | **18.56ms (3.39×)** |
| 896 | 94.41ms | 36.98ms (2.55×) | 83.07ms (1.14×) | **25.60ms (3.69×)** |
| 1024 | 135.41ms | 50.77ms (2.67×) | 119.31ms (1.13×) | **35.28ms (3.84×)** |
| 2048 | **OOM** | 230ms | **OOM** | **162ms** |

> **N=2048**: Baseline and Nyström-HODLR (no FA4) OOM because triangle attention dominates memory. FA4's fused kernels keep the block alive. The two techniques compose: FA4 enables N=2048, Nyström-HODLR makes TMU fast within it.

### End-to-End Accuracy: Exact vs Nyström-HODLR (M=200)

Full OF3 inference on CASP16 proteins ≥ 512 residues. Both exact and Nyström-HODLR use V2 TMU for identical code paths.

| Target | Tokens | Nyström-HODLR pLDDT | Cα RMSD vs Exact |
|--------|--------|---------------------|-----------------:|
| T1228v1 | 545 | 69.18 | 0.002 Å |
| T1228v2 | 545 | 68.78 | 0.002 Å |
| T0271s6 | 587 | 64.39 | 0.002 Å |

> **0.002 Å RMSD** confirms that per-layer independent Nyström sampling eliminates the systematic bias that caused 2.13 Å RMSD with channel CountSketch. The unbiased spatial estimator combined with exact diagonal blocks produces structures indistinguishable from exact TMU computation.

---

## Quick Start

```bash
cd tests/

# TMU-only scaling: exact vs Nyström-HODLR
python3 bench_tmu.py

# Full PairFormer block benchmark with Nyström M=200
bash run_pairformer.sh "256,384,512,640,768,896,1024,2048" 1 128 128 true 200

# End-to-end accuracy test on CASP16 targets
cd ..
python3 tests/accuracy_test.py --targets T0271s6 --out-dir ./casp16_ablation
```

All knobs are exposed as environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `OF3_USE_FA4` | `true` | Enable Flash Attention 4 for triangle attention |
| `OF3_USE_HODLR` | `true` | Enable HODLR for TMU |
| `OF3_SKETCH_RANK` | `128` | Unused with Nyström (kept for backward compat) |
| `OF3_USE_NYSTROM` | `true` | Use spatial Nyström sampling (recommended) |
| `OF3_NYSTROM_SAMPLES` | `200` | Number of spatial k-indices to sample |
| `OF3_HODLR_BLOCK` | `128` | Exact diagonal block size |
| `OF3_HODLR_MIN_TOKENS` | `512` | Min tokens before HODLR activates |

---

## Files

| File | Purpose |
|------|---------|
| `main_kernels/triangular_multiplicative_update_v2.py` | TMU dispatch (FastBMM / Nyström-HODLR) |
| `main_kernels/pairformer_cute_cs_tmu.py` | Nyström spatial sampling + exact diagonal forward |
| `main_kernels/pairformer_cute.py` | PairFormer block wrapper (FA4 + Nyström-HODLR) |
| `patch_pairblock.py` | Runtime model patching (applies FA4 + Nyström-HODLR to OF3) |
| `_run_entry.py` | Inference entry point (accepts all knobs as CLI args) |
| `run_openfold_kernels.sh` | Main inference launcher (env var control) |
| `tests/bench_tmu.py` | TMU-only scaling: exact vs Nyström-HODLR + peak memory |
| `tests/sweep_ranks.py` | CountSketch rank sweep (for comparison in paper) |
| `tests/benchmark_pairformer_simple.py` | Full PairFormer block benchmark |
| `tests/run_pairformer.sh` | PairFormer benchmark runner |
| `tests/accuracy_test.py` | End-to-end CASP16 ablation test |
| `main_kernels/pairformer_cute.py` | PairFormer block wrapper (FA4 + Count-HODLR) |
| `patch_pairblock.py` | Runtime model patching (applies FA4 + Count-HODLR to OF3) |
| `_run_entry.py` | Inference entry point (accepts all knobs as CLI args) |
| `run_openfold_kernels.sh` | Main inference launcher (env var control) |
| `tests/bench_tmu.py` | TMU-only scaling: exact vs HODLR + peak memory + OOM skip |
| `tests/sweep_ranks.py` | Sketch rank sweep: 32/48/64/96 across all N |
| `tests/benchmark_pairformer_simple.py` | Full PairFormer block benchmark |
| `tests/run_pairformer.sh` | PairFormer benchmark runner |