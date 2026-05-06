# Count-HODLR: Exact-Local, Approximate-Global Triangular Multiplicative Updates for Scalable Protein Structure Prediction

## TL;DR

We accelerate the **Triangular Multiplicative Update (TMU)** inside AlphaFold 3's Pairformer by up to **1.58×** at N=2048, with no retraining.

The Pairformer has two O(N³) bottlenecks per block: **triangle attention** and **TMU**. This repo attacks both independently:

- **FA4** (Flash Attention 4): accelerates triangle attention via fused HBM-efficient kernels — gives **1.5–2.0× full-block speedup** at N=512–1024 and is the dominant win in end-to-end inference
- **Count-HODLR**: accelerates TMU by sketching off-diagonal interactions via weight-first CountSketch — gives **1.0–1.58× TMU-only speedup** at N=512–2048 (at `c_hidden=128`, `r=64`)

Combined (FA4 + Count-HODLR), the full Pairformer block reaches **2.0–2.8×** over the OF3 baseline at N=512–1024 when benchmarked at `c_hidden=256` (synthetic). At the model's actual `c_hidden=128`, the TMU speedup is **1.0–1.58×** and FA4 remains the primary driver.

Short sequences (N < 512): exact dense `torch.bmm`. Long sequences (N ≥ 512): Count-HODLR activates. Both are drop-in — no retraining required.

---

## Algorithm

The TMU computes $Z_{ij} = \sum_k A_{ik} \cdot B_{jk}$ where $A = Z W_A^\top$, $B = Z W_B^\top$ — $O(N^3)$. 

**Key trick**: we sketch the tiny weight matrix $W_A \in \mathbb{R}^{c \times d}$ first, not the data tensor $A \in \mathbb{R}^{N \times N \times c}$. Since $\text{CountSketch}(Z W_A^\top) = Z \cdot \text{CountSketch}(W_A)^\top$ by linearity, we hash $256 \times 128$ weights into $r=128$ bins (negligible cost), then project $Z$ directly into sketch space and compute the TMU via `torch.bmm` at $O(N^2 r d + N^3 r)$.

**Count-HODLR** additionally computes exact dense TMU on $G$ diagonal blocks ($$O(G B^3 c)$$) and splices them in, guaranteeing exact local interactions where folding physics demand it. Off-diagonal blocks remain sketched with bounded error $\propto 1/\sqrt{r}$.

**Dispatch**: FastBMM (exact, $$O(N^3)$$) for N < 512; Count-HODLR (exact diag + sketched) for N ≥ 512. Both drop-in, no retraining.

---

## Results (H100, bf16, batch=1)

FastBMM: our exact dense TMU (fused projections + `torch.bmm`, identical math to baseline).  


Count-HODLR: weight-first CountSketch on off-diagonal blocks + exact dense on diagonal blocks.

### Pairformer Results
| N | Baseline | FastBMM | FastBMM+FA4 | Count-HODLR | Count-HODLR+FA4 |
|---|---------|---------|-------------|-------------|----------------:|
| 256 | 4.53ms | 4.50ms (1.01x) | 3.00ms (1.51x) | 4.80ms (0.94x) | 3.31ms (1.37x) |
| 384 | 11.53ms | 11.49ms (1.00x) | 6.55ms (1.76x) | 11.46ms (1.01x) | 6.54ms (1.76x) |
| 512 | 23.37ms | 23.50ms (0.99x) | 12.55ms (1.86x) | 22.48ms (1.04x) | **11.54ms (2.03x)** |
| 640 | 46.09ms | 46.72ms (0.99x) | 25.18ms (1.83x) | 41.81ms (1.10x) | **20.34ms (2.27x)** |
| 768 | 76.87ms | 77.50ms (0.99x) | 40.61ms (1.89x) | 67.47ms (1.14x) | **30.57ms (2.51x)** |
| 896 | 114.54ms | 115.64ms (0.99x) | 57.92ms (1.98x) | 100.25ms (1.14x) | **42.81ms (2.68x)** |
| 1024 | 164.27ms | 165.91ms (0.99x) | 80.92ms (2.03x) | 142.38ms (1.15x) | **57.83ms (2.84x)** |

### TMU Results (C_hidden=128, r=64, H100, bf16, batch=1)

| N | Exact-BMM (ms) | HODLR (ms) | Speedup |
|--:|---------------:|-----------:|--------:|
| 256 | 0.57 | 0.75 | 0.77x |
| 384 | 1.26 | 1.41 | 0.90x |
| 512 | 2.39 | 2.39 | 1.00x |
| 640 | 4.92 | 3.94 | 1.25x |
| 768 | 8.15 | 5.95 | 1.37x |
| 896 | 11.60 | 8.18 | 1.42x |
| 1024 | 15.77 | 10.57 | 1.49x |
| 1182 | 22.37 | 14.77 | 1.51x |
| 1536 | 35.76 | 23.43 | 1.53x |
| 2048 | 65.67 | 41.43 | **1.58x** |
---

## Quick Start

```bash
# Full benchmark pipeline
bash script.sh

# Single sequence length
bash script.sh 512

# TMU-only scaling analysis
python3 main_kernels/benchmark_tmu.py --seq-lengths "128,256,...,1024" --tmu-only
```
To run long sequences, we have provided some examples of long protein sequences inside a folder `/long_sequences`

```
OF3_USE_HODLR=true  bash run_openfold_kernels.sh long_sequences/query_pcna_hexamer.json 

```

---

## Files

| File | Purpose |
|------|---------|
| `main_kernels/triangular_multiplicative_update_v2.py` | TMU dispatch (FastBMM / Count-HODLR) |
| `main_kernels/pairformer_cute_cs_tmu.py` | Weight-first CountSketch + Count-HODLR forward |
| `main_kernels/pairformer_cute.py` | PairFormer block wrapper |
| `main_kernels/benchmark_tmu.py` | TMU-only scaling benchmark |
| `benchmark_pairformer_simple.py` | Full PairFormer block benchmark |
| `script.sh` | Pipeline runner