#!/bin/bash
# ============================================================================
# PairFormer Kernel Benchmark
# Baseline | FastBMM | FastBMM+FA4 | Count-HODLR | Count-HODLR+FA4
# + cuEquivariance TMU | + CUDA Graph Buckets
# N = 256..4096
# ============================================================================
set -euo pipefail

GREEN='\033[0;32m'; BLUE='\033[0;34m'; YELLOW='\033[1;33m'; NC='\033[0m'
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
KERNELS_DIR="$( cd "${SCRIPT_DIR}/.." && pwd )"
cd "$SCRIPT_DIR"

command -v nvidia-smi &>/dev/null && nvidia-smi -L &>/dev/null && echo -e "${GREEN}GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)${NC}"
command -v conda &>/dev/null && source ~/miniconda3/bin/activate kernel 2>/dev/null && echo -e "${GREEN}Python: $(python3 --version)${NC}"

export PYTHONPATH="${PYTHONPATH:-}:${KERNELS_DIR}/main_kernels:${KERNELS_DIR}:${KERNELS_DIR}/.."

SEQ_LENGTHS="${1:-256,384,512,640,768,896,1024,2048,4096}"
BATCH="${2:-1}"
C_HIDDEN="${3:-256}"
SKETCH_RANK="${4:-128}"
NYSTROM="${5:-true}"
SAMPLING_DIVISOR="${6:-5}"
CUEQ="${7:-false}"
GRAPH_BUCKETS="${8:-false}"
FP8="${9:-false}"

echo ""
echo -e "${BLUE}====================================================================${NC}"
echo -e "${BLUE}  Baseline | FastBMM | FastBMM+FA4 | Count-HODLR | Count-HODLR+FA4${NC}"
echo -e "${BLUE}  N: ${YELLOW}${SEQ_LENGTHS}${NC}  batch: ${YELLOW}${BATCH}${NC}  hidden: ${YELLOW}${C_HIDDEN}${NC}  sketch: ${YELLOW}${SKETCH_RANK}${NC}  nystrom: ${YELLOW}${NYSTROM}${NC}  div: ${YELLOW}${SAMPLING_DIVISOR}${NC}"
echo -e "${BLUE}  cueq: ${YELLOW}${CUEQ}${NC}  graph-buckets: ${YELLOW}${GRAPH_BUCKETS}${NC}  fp8: ${YELLOW}${FP8}${NC}"
echo -e "${BLUE}====================================================================${NC}"

NYSTROM_FLAG=""
[[ "${NYSTROM}" == "true" ]] && NYSTROM_FLAG="--nystrom"
CUEQ_FLAG=""
[[ "${CUEQ}" == "true" ]] && CUEQ_FLAG="--cueq"
GRAPH_FLAG=""
[[ "${GRAPH_BUCKETS}" == "true" ]] && GRAPH_FLAG="--graph-buckets"
FP8_FLAG=""
[[ "${FP8}" == "true" ]] && FP8_FLAG="--fp8"

python3 benchmark_pairformer_simple.py \
    --seq-lengths "$SEQ_LENGTHS" \
    --batch "$BATCH" \
    --c-hidden "$C_HIDDEN" \
    --sketch-rank "$SKETCH_RANK" \
    ${NYSTROM_FLAG} \
    ${CUEQ_FLAG} \
    ${GRAPH_FLAG} \
    ${FP8_FLAG} \
    --sampling-divisor "$SAMPLING_DIVISOR"

echo ""
echo -e "${GREEN}Done. Results with c_hidden=${C_HIDDEN}, sketch_rank=${SKETCH_RANK}${NC}"