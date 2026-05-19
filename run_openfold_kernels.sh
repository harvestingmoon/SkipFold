#!/bin/bash
# ============================================================================
# Run OpenFold3 inference with CuTe/FA4 kernels (PairBlock monkey-patch)
#
# Usage:
#   bash run_openfold_kernels.sh <query.json> [OPTIONS]
#
# Required:
#   query.json              Path to query JSON (see examples/example_inference_inputs/)
# Examples:
#   bash run_openfold_kernels.sh query.json
#   OF3_USE_HODLR=true bash run_openfold_kernels.sh query.json
#   OF3_MSA_SERVER=false OF3_RUNNER_YAML=my.yml bash run_openfold_kernels.sh query.json
# ============================================================================


# to test for FA4 + Nystrom div

# OF3_USE_FA4=true OF3_USE_HODLR=true OF3_USE_NYSTROM=true \
#   OF3_SKETCH_RANK=128 OF3_SAMPLING_DIVISOR=4 \
#   OF3_MSA_SERVER=false OF3_OUTPUT="${PWD}/speed_1263_nystrom" \
#   bash run_openfold_kernels.sh casp16_timed/queries/T0257.json 2>&1 | grep -E "timer|PairFormer"


set -euo pipefail

# ── system-level GPU memory optimizations ─────────────────────────────────
# expandable_segments reduces fragmentation for large tensor workloads
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

GREEN='\033[0;32m'; BLUE='\033[0;34m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'

# ── locate this script's directory ──────────────────────────────────────────
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
OF3_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"

# ── parse arguments ──────────────────────────────────────────────────────────
if [[ $# -lt 1 ]]; then
    echo -e "${RED}Usage: bash run_openfold_kernels.sh <query.json> [OPTIONS]${NC}"
    echo ""
    echo "  Override defaults with environment variables:"
    echo "    OF3_CKPT, OF3_OUTPUT, OF3_USE_FA4, OF3_USE_FAST_TMU,"
    echo "    OF3_USE_HODLR, OF3_MSA_SERVER, OF3_RUNNER_YAML"
    exit 1
fi
QUERY_JSON="$1"
shift

# ── defaults ─────────────────────────────────────────────────────────────────
OF3_CKPT="${OF3_CKPT:-${HOME}/.openfold3/of3-p2-155k.pt}"
OF3_OUTPUT="${OF3_OUTPUT:-${SCRIPT_DIR}/openfold_output}"
OF3_USE_FA4="${OF3_USE_FA4:-true}"
OF3_USE_FAST_TMU="${OF3_USE_FAST_TMU:-false}"
OF3_USE_HODLR="${OF3_USE_HODLR:-false}"
OF3_SKETCH_RANK="${OF3_SKETCH_RANK:-64}"
OF3_HODLR_BLOCK="${OF3_HODLR_BLOCK:-128}"
OF3_HODLR_MIN_TOKENS="${OF3_HODLR_MIN_TOKENS:-512}"
OF3_USE_NYSTROM="${OF3_USE_NYSTROM:-false}"
OF3_SAMPLING_DIVISOR="${OF3_SAMPLING_DIVISOR:-3}"
OF3_USE_SAD_HODLR="${OF3_USE_SAD_HODLR:-false}"
OF3_SAD_DILATION="${OF3_SAD_DILATION:-4}"
OF3_SAD_ANCHOR_WIDTH="${OF3_SAD_ANCHOR_WIDTH:-16}"
OF3_USE_FP8_TRANSITION="${OF3_USE_FP8_TRANSITION:-false}"
OF3_USE_CUTEDSL_TRANSITION="${OF3_USE_CUTEDSL_TRANSITION:-false}"
OF3_USE_DEEPFUSION_TRANSITION="${OF3_USE_DEEPFUSION_TRANSITION:-false}"
OF3_USE_FUSED_QKV_TRIANGLE_ATTENTION="${OF3_USE_FUSED_QKV_TRIANGLE_ATTENTION:-false}"
OF3_USE_PARALLEL_TMU="${OF3_USE_PARALLEL_TMU:-false}"
OF3_USE_TORCH_COMPILE="${OF3_USE_TORCH_COMPILE:-false}"
OF3_USE_PERSISTENT_BUFFER="${OF3_USE_PERSISTENT_BUFFER:-false}"
OF3_USE_WARMSTART_RECYCLE="${OF3_USE_WARMSTART_RECYCLE:-false}"
OF3_USE_GRAPH_BUCKETS="${OF3_USE_GRAPH_BUCKETS:-false}"
OF3_USE_CUEQ="${OF3_USE_CUEQ:-false}"
OF3_GRAPH_MIN_TOKENS="${OF3_GRAPH_MIN_TOKENS:-128}"
OF3_GRAPH_MAX_TOKENS="${OF3_GRAPH_MAX_TOKENS:-384}"
OF3_GRAPH_BUCKET_SIZES="${OF3_GRAPH_BUCKET_SIZES:-128,256,384,512,768,1024,1536,2048,4096}"
OF3_GRAPH_MODE="${OF3_GRAPH_MODE:-per-block}"
OF3_SUPERBLOCK_SIZE="${OF3_SUPERBLOCK_SIZE:-4}"
OF3_PRECISION="${OF3_PRECISION:-bf16-mixed}"
OF3_CHUNK_SIZE="${OF3_CHUNK_SIZE:-none}"
OF3_PER_SAMPLE_TOKEN_CUTOFF="${OF3_PER_SAMPLE_TOKEN_CUTOFF:-}"
OF3_MSA_SERVER="${OF3_MSA_SERVER:-true}"
OF3_RUNNER_YAML="${OF3_RUNNER_YAML:-}"
OF3_PROFILE="${OF3_PROFILE:-false}"

# ── resolve python from conda env ────────────────────────────────────────────
# Try conda activation first; fall back to well-known miniconda3 paths.
CONDA_ENV_PYTHON=""

# 1. Try to source conda init if available
CONDA_BASE=""
if command -v conda &>/dev/null; then
    CONDA_BASE="$(conda info --base 2>/dev/null)"
elif [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
    CONDA_BASE="${HOME}/miniconda3"
elif [[ -f "/opt/miniconda3/etc/profile.d/conda.sh" ]]; then
    CONDA_BASE="/opt/miniconda3"
fi

if [[ -n "$CONDA_BASE" && -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1090
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
    conda activate kernel 2>/dev/null || true
fi

# 2. Prefer the 'kernel' env python if it exists
for _candidate in \
    "${CONDA_BASE}/envs/kernel/bin/python3" \
    "${HOME}/miniconda3/envs/kernel/bin/python3" \
    "/opt/miniconda3/envs/kernel/bin/python3"; do
    if [[ -x "$_candidate" ]]; then
        CONDA_ENV_PYTHON="$_candidate"
        break
    fi
done

if [[ -x "$CONDA_ENV_PYTHON" ]]; then
    PYTHON="$CONDA_ENV_PYTHON"
    echo -e "${GREEN}Python: $PYTHON${NC}"
elif command -v python3 &>/dev/null; then
    PYTHON="$(command -v python3)"
    echo -e "${YELLOW}Warning: 'kernel' env not found, using: $PYTHON${NC}"
else
    echo -e "${RED}Error: no python3 found${NC}"; exit 1
fi

# ── PYTHONPATH: kernels first so patch_pairblock is importable ────────────────
export PYTHONPATH="${SCRIPT_DIR}:${SCRIPT_DIR}/main_kernels:${OF3_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# ── validate inputs ───────────────────────────────────────────────────────────
if [[ ! -f "$QUERY_JSON" ]]; then
    echo -e "${RED}Error: query JSON not found: $QUERY_JSON${NC}"
    exit 1
fi
if [[ ! -f "$OF3_CKPT" ]]; then
    echo -e "${RED}Error: checkpoint not found: $OF3_CKPT${NC}"
    echo "  Set OF3_CKPT=/path/to/checkpoint.pt or download weights first."
    exit 1
fi

mkdir -p "$OF3_OUTPUT"

# ── print banner ──────────────────────────────────────────────────────────────
echo ""
echo -e "${BLUE}====================================================================${NC}"
echo -e "${BLUE}  OpenFold3 + CuTe/FA4 Kernels${NC}"
echo -e "${BLUE}====================================================================${NC}"
echo -e "  Query   : ${YELLOW}${QUERY_JSON}${NC}"
echo -e "  Ckpt    : ${YELLOW}${OF3_CKPT}${NC}"
echo -e "  Output  : ${YELLOW}${OF3_OUTPUT}${NC}"
echo -e "  FA4     : ${YELLOW}${OF3_USE_FA4}${NC}"
echo -e "  FastTMU : ${YELLOW}${OF3_USE_FAST_TMU}${NC}"
echo -e "  HODLR   : ${YELLOW}${OF3_USE_HODLR}${NC}"
echo -e "  SketchR : ${YELLOW}${OF3_SKETCH_RANK}${NC}"
echo -e "  HODLR blk: ${YELLOW}${OF3_HODLR_BLOCK}${NC}"
echo -e "  HODLR thr: ${YELLOW}${OF3_HODLR_MIN_TOKENS}${NC}"
echo -e "  Nyström  : ${YELLOW}${OF3_USE_NYSTROM}${NC}"
echo -e "  NystDiv  : ${YELLOW}${OF3_SAMPLING_DIVISOR}${NC}"
echo -e "  SAD-HODLR: ${YELLOW}${OF3_USE_SAD_HODLR}${NC}"
echo -e "  SAD-Dil  : ${YELLOW}${OF3_SAD_DILATION}${NC}"
echo -e "  SAD-Anc  : ${YELLOW}${OF3_SAD_ANCHOR_WIDTH}${NC}"
echo -e "  FP8 trans: ${YELLOW}${OF3_USE_FP8_TRANSITION}${NC}"
echo -e "  CuTeDSL t: ${YELLOW}${OF3_USE_CUTEDSL_TRANSITION}${NC}"
echo -e "  DeepFusion: ${YELLOW}${OF3_USE_DEEPFUSION_TRANSITION}${NC}"
echo -e "  FusedQKV : ${YELLOW}${OF3_USE_FUSED_QKV_TRIANGLE_ATTENTION}${NC}"
echo -e "  ParallelTMU: ${YELLOW}${OF3_USE_PARALLEL_TMU}${NC}"
echo -e "  torch.compile: ${YELLOW}${OF3_USE_TORCH_COMPILE}${NC}"
echo -e "  PersistBuf: ${YELLOW}${OF3_USE_PERSISTENT_BUFFER}${NC}"
echo -e "  WarmStart: ${YELLOW}${OF3_USE_WARMSTART_RECYCLE}${NC}"
echo -e "  GraphBkt : ${YELLOW}${OF3_USE_GRAPH_BUCKETS}${NC}"
echo -e "  Graph rng: ${YELLOW}${OF3_GRAPH_MIN_TOKENS}..${OF3_GRAPH_MAX_TOKENS}${NC}"
echo -e "  Graph bkt: ${YELLOW}${OF3_GRAPH_BUCKET_SIZES}${NC}"
echo -e "  Graph mod: ${YELLOW}${OF3_GRAPH_MODE}${NC}"
echo -e "  Superblk : ${YELLOW}${OF3_SUPERBLOCK_SIZE}${NC}"
echo -e "  Precision: ${YELLOW}${OF3_PRECISION}${NC}"
echo -e "  ChunkSz  : ${YELLOW}${OF3_CHUNK_SIZE}${NC}"
echo -e "  PerSmplC : ${YELLOW}${OF3_PER_SAMPLE_TOKEN_CUTOFF:-default}${NC}"
echo -e "  cuEquiv  : ${YELLOW}${OF3_USE_CUEQ}${NC}"
echo -e "  MSA srv : ${YELLOW}${OF3_MSA_SERVER}${NC}"
echo -e "  Profile : ${YELLOW}${OF3_PROFILE}${NC}"
[[ -n "$OF3_RUNNER_YAML" ]] && echo -e "  YAML    : ${YELLOW}${OF3_RUNNER_YAML}${NC}"
echo -e "${BLUE}====================================================================${NC}"
echo ""

T_START=$(date +%s%3N)   # milliseconds since epoch
echo -e "${BLUE}[timer] started at $(date '+%Y-%m-%d %H:%M:%S')${NC}"

# ── build python launch command ───────────────────────────────────────────────
# Use _run_entry.py (a real file) instead of a heredoc so that Python's
# multiprocessing forkserver can re-import __main__ without hitting stdin.

RUNNER_YAML_ARG=""
[[ -n "$OF3_RUNNER_YAML" ]] && RUNNER_YAML_ARG="--runner-yaml ${OF3_RUNNER_YAML}"

$PYTHON "${SCRIPT_DIR}/_run_entry.py" \
    "$QUERY_JSON" "$OF3_CKPT" "$OF3_OUTPUT" \
    "$OF3_USE_FA4" "$OF3_USE_HODLR" "$OF3_MSA_SERVER" \
    "$OF3_SKETCH_RANK" "$OF3_HODLR_BLOCK" "$OF3_HODLR_MIN_TOKENS" \
    "$OF3_USE_NYSTROM" "$OF3_SAMPLING_DIVISOR" \
    "$OF3_USE_SAD_HODLR" "$OF3_SAD_DILATION" "$OF3_SAD_ANCHOR_WIDTH" \
    "$OF3_USE_FP8_TRANSITION" "$OF3_USE_GRAPH_BUCKETS" \
    "$OF3_USE_CUEQ" \
    "$OF3_GRAPH_MIN_TOKENS" "$OF3_GRAPH_MAX_TOKENS" \
    "$OF3_GRAPH_BUCKET_SIZES" "$OF3_GRAPH_MODE" "$OF3_SUPERBLOCK_SIZE" \
    "$OF3_PRECISION" "$OF3_CHUNK_SIZE" "$OF3_PER_SAMPLE_TOKEN_CUTOFF" \
    "$OF3_USE_CUTEDSL_TRANSITION" \
    "$OF3_USE_DEEPFUSION_TRANSITION" \
    "$OF3_USE_FUSED_QKV_TRIANGLE_ATTENTION" \
    "$OF3_USE_PARALLEL_TMU" \
    "$OF3_USE_TORCH_COMPILE" \
    "$OF3_USE_PERSISTENT_BUFFER" \
    "$OF3_USE_WARMSTART_RECYCLE" \
    ${RUNNER_YAML_ARG} "$@"

echo ""
T_END=$(date +%s%3N)
T_ELAPSED_MS=$(( T_END - T_START ))
T_SEC=$(( T_ELAPSED_MS / 1000 ))
T_MS=$(( T_ELAPSED_MS % 1000 ))
T_MIN=$(( T_SEC / 60 ))
T_SEC_R=$(( T_SEC % 60 ))
echo -e "${BLUE}[timer] finished at $(date '+%Y-%m-%d %H:%M:%S')${NC}"
echo -e "${GREEN}[timer] elapsed: ${T_MIN}m ${T_SEC_R}s ${T_MS}ms  (${T_ELAPSED_MS} ms total)${NC}"
echo -e "${GREEN}Done. Results written to: ${OF3_OUTPUT}${NC}"
