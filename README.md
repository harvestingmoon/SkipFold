# SkipFold: Test-Time Dynamic Depth for Scalable Biomolecular Inference

Official implementation of SkipFold — a retraining-free test-time dynamic-depth method for recycling-based biomolecular inference. SkipFold applies **Warm-Start Recycling**: later recycling iterations skip early PairFormer blocks and execute only a suffix of the stack, exploiting the fact that the recycled pair representation is already partially refined.

📄 **Paper:** [`skipfold.pdf`](skipfold.pdf) — accepted at **AANN 2026** (6th International Conference on Advanced Algorithms and Neural Networks), August 7–9, 2026, Qingdao, China. IEEE published (ISBN: 979-8-3195-1977-1).

## Repository Structure

```
.
├── main_kernels/           # CUDA kernel implementations (14 files)
│   ├── pairformer_cute.py  # Core PairFormer with CuTe
│   ├── recycle_pipeline.py # Warm-Start Recycling pipeline
│   ├── triangular_*.py     # Triangle attention and multiplicative updates
│   ├── attention_*.py      # FlashAttention-4 integration
│   └── ...
├── tests/                  # Benchmark and ablation scripts
│   ├── run_casp16_benchmark.py    # 50-target CASP16 benchmark
│   ├── run_multiseed_benchmark.py # 3-seed evaluation
│   ├── sweep_block_skip.py        # Forward/inverted block-skip sweep
│   ├── sweep_4iter_floor.py       # 4-iteration floor-value ablation
│   ├── sweep_4iter_multi.py       # Multi-target 4-iteration sweep
│   ├── run_pareto_eval.py         # Pareto frontier evaluation
│   ├── compute_multi_pareto.py    # Multi-target Pareto analysis
│   └── plot_*.py                  # Figure generation scripts
├── casp16_dataset/        # CASP16 target queries and native PDBs
├── patch_pairblock.py     # Monkey-patch to inject SkipFold into OpenFold3
├── _run_entry.py          # Inference entry point
├── run_openfold_kernels.sh# Launcher script
└── requirements.txt       # Python dependencies
```

## Requirements

- Python 3.12+
- PyTorch 2.5+
- NVIDIA H100 GPU (80 GB HBM3) recommended
- OpenFold3 weights (`of3-p2-155k.pt`) at `~/.openfold3/`

```bash
pip install -r requirements.txt
```

## Usage

### Single inference pass

Run SkipFold on a single CASP16 target with the deployed schedule $(0,40,40,40)$:

```bash
OF3_USE_FA4=true \
OF3_USE_CUEQ=true \
OF3_USE_WARMSTART_RECYCLE=true \
OF3_WARMSTART_SCHEDULE="0,40,40,40" \
OF3_OUTPUT=./output \
bash run_openfold_kernels.sh casp16_dataset/queries/T0271s6.json
```

Baseline (full model without SkipFold):

```bash
OF3_USE_FA4=true \
OF3_USE_CUEQ=true \
OF3_USE_WARMSTART_RECYCLE=false \
OF3_OUTPUT=./output \
bash run_openfold_kernels.sh casp16_dataset/queries/T0271s6.json
```

### CASP16 benchmark (single seed)

```bash
python3 tests/run_casp16_benchmark.py
```

### Multi-seed evaluation (3 seeds, as in the paper)

```bash
python3 tests/run_multiseed_benchmark.py
```

### Ablation experiments

**2-iteration forward/inverted block-skip sweep** (7 targets):

```bash
python3 tests/sweep_block_skip.py
```

**4-iteration floor-value ablation** (single target):

```bash
python3 tests/sweep_4iter_floor.py
```

**4-iteration multi-target sweep** (5 targets):

```bash
python3 tests/sweep_4iter_multi.py
```

**Pareto frontier evaluation**:

```bash
python3 tests/run_pareto_eval.py
```

## Key Results

All experiments on a single NVIDIA H100 80 GB GPU using AlphaFold 3 weights (`of3-p2-155k.pt`) without fine-tuning. TM-scores measure fidelity to the full 4-iteration model output, not native-structure accuracy.

### Hardware-Exact Baseline (T0271s6, N=587)

| Config | Time (ms) | Blocks | TM | Type |
|--------|-----------|--------|----|------|
| Vanilla PyTorch | 8,324 | 212 | — | reference |
| + FA4 + CUEQ | 3,216 | 212 | 1.000 | hw-exact |
| + torch.compile | ~2,200 | 212 | 1.000 | hw-exact |
| **+ WarmStart (SkipFold)** | **1,440** | **92** | **0.944** | **algorithmic** |
| + WarmStart + compile | 1,452 | 92 | 0.944 | redundant |

### CASP16 Multi-Seed Evaluation (48 targets, 3 seeds)

Schedule `(0, 40, 40, 40)` — uniform across all targets, no per-protein tuning.

| Category | # | Speedup | Mean TM | 95% CI | σ | Sub-noise |
|----------|---|---------|---------|--------|---|-----------|
| FM | 24 | 56.5% | 0.860 | ±0.040 | 0.094 | 3/24 |
| TBM | 24 | 55.9% | 0.894 | ±0.033 | 0.076 | 5/24 |
| Short (N < 300) | 20 | 57.4% | 0.799 | ±0.034 | 0.071 | 0/20 |
| Medium (300–800) | 19 | 55.3% | 0.924 | ±0.020 | 0.043 | 5/19 |
| Long (N > 800) | 9 | 54.8% | 0.954 | ±0.017 | 0.022 | 3/9 |
| **Overall** | **48** | **56.2%** | **0.877** | **±0.026** | **0.086** | **8/48** |

- **Block reduction:** 56% (212 → 92 blocks), ~35% wall-clock over compiled baseline
- Short proteins show largest fidelity loss (mean TM 0.799); medium/long retain high fidelity (0.924 / 0.954)
- Only 8/48 targets have sub-noise CIs — single-seed measurements are unreliable for most proteins

### 4-Iteration Floor: k=40 vs k=36 (5 targets)

| Target | Type | N | TM₃₆ | TM₄₀ | Δ | Winner |
|--------|------|---|-------|------|---|--------|
| T0271s6 | Med-FM | 587 | 0.9319 | **0.9440** | +0.012 | ✓ |
| S17 | Sh-TBM-e | 261 | 0.8885 | **0.9186** | +0.030 | ✓ |
| S02 | Sh-TBM-h | 147 | 0.7941 | **0.8316** | +0.038 | ✓ |
| M14 | Med-FM-e | 724 | **0.9482** | 0.9430 | −0.005 | — |
| M01 | Lg-TBM | 1210 | **0.9684** | 0.9683 | −0.000 | — |

k=40 is strictly better on 3/5 targets and within noise on the remaining 2 — a well-supported operating floor.

### Multi-Target Pareto Operating Points (7-target pilot, 2-iter)

| Target | Best TM | Best k | Blocks | ΔTM | Savings | Within 95%? |
|--------|---------|--------|--------|-----|---------|-------------|
| S16 (Sh-FM-h) | 0.718 | 34 | 74 | −0.283 | 31.5% | — |
| S17 (Sh-TBM-e) | 0.917 | 4 | 104 | −0.083 | 3.7% | — |
| M14 (Md-FM-e) | 0.954 | 34 | 74 | −0.046 | 31.5% | ✓ |
| T0271s6 (Md-FM) | 0.957 | 20 | 88 | +0.021 | 18.5% | ✓ |
| S02 (Sh-TBM-h) | 0.844 | 34 | 74 | −0.156 | 31.5% | — |
| M01 (Lg-TBM) | 0.975 | 4 | 104 | −0.025 | 3.7% | ✓ |
| M05 (Lg-FM-e) | 0.987 | 20 | 88 | −0.013 | 18.5% | ✓ |

### Per-Component Latency (seconds)

| Target | N | Config | Total | PF Time | Non-PF |
|--------|---|--------|-------|---------|--------|
| S16 | 147 | Baseline | 10.6 | 1.8 | 8.9 |
| | | SkipFold | 12.5 | 0.5 | 12.0 |
| M14 | 724 | Baseline | 54.5 | 39.8 | 14.7 |
| | | SkipFold | 47.9 | 12.4 | 35.5 |
| M01 | 1210 | Baseline | 89.1 | 70.6 | 18.6 |
| | | SkipFold | 78.0 | 25.8 | 52.2 |

PF fraction grows with N (17% → 73% → dominant), confirming SkipFold's benefit is most pronounced at proteome scale.

### Deployment Guidance

- **Medium/long proteins (N ≥ 300):** Use `(0, 40, 40, 40)` — high fidelity at 56% block reduction.
- **Short proteins (N < 300):** Use conservative schedules (e.g., `(0, 8, 8, 8)`) or omit skipping until per-target validation.
- **When in doubt:** Run one 2-iteration forward sweep on a representative target to find the stable tail regime.

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OF3_USE_FA4` | Enable FlashAttention-4 | `true` |
| `OF3_USE_CUEQ` | Enable cuEquivariance | `true` |
| `OF3_USE_WARMSTART_RECYCLE` | Enable SkipFold | `false` |
| `OF3_WARMSTART_SCHEDULE` | Skip schedule (e.g., `0,40,40,40`) | — |
| `OF3_OUTPUT` | Output directory | — |
| `OF3_NUM_RECYCLES` | Number of recycling iterations | `3` (4 total) |
| `OF3_SEEDS` | Comma-separated seeds (e.g., `42,123,777`) | `42` |
| `OF3_PRECISION` | Precision (`bf16-mixed`, `fp16`, `fp32`) | `bf16-mixed` |

## Citation

```bibtex
@inproceedings{lee2026skipfold,
  title={SkipFold: Test-Time Dynamic Depth for Scalable Biomolecular Inference},
  author={Lee, Wen Yeong and Tan, Darren and McLoughlin, Ian and Ng, Aik Beng and Wang, Zhengkui and See, Simon},
  booktitle={6th International Conference on Advanced Algorithms and Neural Networks (AANN 2026)},
  year={2026},
  address={Qingdao, China},
  note={IEEE, ISBN: 979-8-3195-1977-1}
}
```

## License

See LICENSE in the repository root. AlphaFold3 weights are subject to their own terms of use.
