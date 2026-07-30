# SkipFold: Test-Time Dynamic Depth for Scalable Biomolecular Inference

Official implementation of SkipFold — a retraining-free test-time dynamic-depth method for recycling-based biomolecular inference. SkipFold applies **Warm-Start Recycling**: later recycling iterations skip early PairFormer blocks and execute only a suffix of the stack, exploiting the fact that the recycled pair representation is already partially refined.

Paper accepted at [venue TBD].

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

| Category | Targets | Mean TM | Sub-noise |
|----------|---------|---------|-----------|
| FM | 24 | 0.860 | 3/24 |
| TBM | 24 | 0.894 | 5/24 |
| Short (N<300) | 20 | 0.799 | 0/20 |
| Medium | 19 | 0.924 | 5/19 |
| Long (N>800) | 9 | 0.954 | 3/9 |
| **Overall** | **48** | **0.877** | **8/48** |

- **Block reduction:** 56% (212 → 92 blocks)
- **Wall-clock speedup:** ~35% over compiled baseline
- **4-iteration floor validation:** $k=40$ (8 blocks) is the Pareto-optimal floor across 5 targets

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
@article{lee2026skipfold,
  title={SkipFold: Test-Time Dynamic Depth for Scalable Biomolecular Inference},
  author={Lee, Wen Yeong and Tan, Darren and McLoughlin, Ian and Ng, Aik Beng and Wang, Zhengkui and See, Simon},
  year={2026}
}
```

## License

See LICENSE in the repository root. AlphaFold3 weights are subject to their own terms of use.
