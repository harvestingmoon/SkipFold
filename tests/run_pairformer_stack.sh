#!/bin/bash
# ============================================================================
# 48-Layer PairFormer Stack Benchmark
# Baseline | FA4 | FA4+cuEquivariance | FA4+cuEquivariance+GraphBucket
# Focused on exact PairFormer stack speedups.
# ============================================================================
set -euo pipefail

GREEN='\033[0;32m'; BLUE='\033[0;34m'; YELLOW='\033[1;33m'; NC='\033[0m'
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
KERNELS_DIR="$( cd "${SCRIPT_DIR}/.." && pwd )"
cd "$SCRIPT_DIR"

command -v nvidia-smi &>/dev/null && nvidia-smi -L &>/dev/null && echo -e "${GREEN}GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)${NC}"

PYTHON_BIN="python3"
if [[ -x "$HOME/miniconda3/envs/kernel/bin/python3" ]]; then
    PYTHON_BIN="$HOME/miniconda3/envs/kernel/bin/python3"
elif [[ -x "$HOME/miniconda3/bin/python3" ]]; then
    PYTHON_BIN="$HOME/miniconda3/bin/python3"
fi
echo -e "${GREEN}Python: $($PYTHON_BIN --version)${NC}"

export PYTHONPATH="${PYTHONPATH:-}:${KERNELS_DIR}/main_kernels:${KERNELS_DIR}:${KERNELS_DIR}/.."

SEQ_LENGTHS="${1:-128,256,384}"
BATCH="${2:-1}"
ITERS="${3:-5}"
AMORTIZE_OVER="${4:-5}"
DTYPE="${5:-bfloat16}"
VARIANTS="${6:-baseline,fa4,fa4_cueq,fa4_cueq_graph}"
GRAPH_MIN="${7:-128}"
GRAPH_MAX="${8:-384}"
GRAPH_MODE="${9:-per-block}"
SUPERBLOCK_SIZE="${10:-4}"

echo ""
echo -e "${BLUE}====================================================================${NC}"
echo -e "${BLUE}  48-Layer PairFormer Stack Benchmark${NC}"
echo -e "${BLUE}  N: ${YELLOW}${SEQ_LENGTHS}${NC}  batch: ${YELLOW}${BATCH}${NC}  hot iters: ${YELLOW}${ITERS}${NC}  amortize-over: ${YELLOW}${AMORTIZE_OVER}${NC}${BLUE}  dtype: ${YELLOW}${DTYPE}${NC}"
echo -e "${BLUE}  variants: ${YELLOW}${VARIANTS}${NC}"
echo -e "${BLUE}  graph mode: ${YELLOW}${GRAPH_MODE}${NC}  range: ${YELLOW}${GRAPH_MIN}..${GRAPH_MAX}${NC}${BLUE}  superblock_size: ${YELLOW}${SUPERBLOCK_SIZE}${NC}"
echo -e "${BLUE}====================================================================${NC}"

"$PYTHON_BIN" benchmark_pairformer_stack.py \
    --seq-lengths "$SEQ_LENGTHS" \
    --batch "$BATCH" \
    --iters "$ITERS" \
    --amortize-over "$AMORTIZE_OVER" \
    --dtype "$DTYPE" \
    --variants "$VARIANTS" \
    --graph-min-tokens "$GRAPH_MIN" \
    --graph-max-tokens "$GRAPH_MAX" \
    --graph-mode "$GRAPH_MODE" \
    --superblock-size "$SUPERBLOCK_SIZE"

echo ""
echo -e "${GREEN}Done. Stack benchmark finished.${NC}"