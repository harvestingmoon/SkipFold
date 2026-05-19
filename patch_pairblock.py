"""Monkey-patch openfold3's PairBlock with PairformerBlockCute.

Two-phase approach:
  Phase 1 (before model init): patch PairBlock so triangle attention uses FA4.
           TMU is kept as standard so the checkpoint loads with matching keys.
  Phase 2 (after checkpoint load): call upgrade_tmu(model) to swap standard
           TMU → V2 (HODLR) in-place using load_from_original().

Usage:
    import patch_pairblock
    patch_pairblock.apply(use_fa4=True, use_count_hodlr=True)
    # ... model is constructed and checkpoint loaded here ...
    patch_pairblock.upgrade_tmu(lightning_module.model)
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure the kernels directory is on the path before importing anything.
_KERNEL_DIR = Path(__file__).parent / "main_kernels"
_OF3_DIR = Path(__file__).parent.parent
for _p in (_KERNEL_DIR, _OF3_DIR):
    _p_str = str(_p)
    if _p_str not in sys.path:
        sys.path.insert(0, _p_str)

import torch
import torch.nn as nn
from ml_collections import ConfigDict

import openfold3.core.config.default_linear_init_config as lin_init
from pairformer_cute import PairformerBlockCute
from triangular_multiplicative_update_v2 import (
    TriangularMultiplicationOutgoingV2,
    TriangularMultiplicationIncomingV2,
)

# ── kernel feature flags (set by apply()) ────────────────────────────────────
_USE_FA4 = True
_USE_COUNT_HODLR = False
_SKETCH_RANK = 64    # r=64 < c_hidden=128 → O(N²×64) vs exact O(N²×128) → ~2x TMU speedup
_HODLR_BLOCK = 128
_HODLR_MIN_TOKENS = 512  # HODLR only activates when N_tokens >= this
_USE_NYSTROM = False     # spatial Nyström sampling (unbiased, no hash collisions)
_SAMPLING_DIVISOR = 3    # M = ceil(N/divisor), adaptive to sequence length
_USE_SAD_HODLR = False   # shifted anchor-dilated HODLR (deterministic, no variance)
_SAD_DILATION = 4        # stride period for SAD-HODLR
_SAD_ANCHOR_WIDTH = 16   # chain-boundary anchor width
_USE_FP8_TRANSITION = False  # FP8 for transition (feed-forward) GEMMs only
_USE_CUTEDSL_TRANSITION = False  # CuTeDSL GEMM backend for transition layers (exact, SM80+)
_USE_DEEPFUSION_TRANSITION = False  # DeepFusion: fused LN+SwiGLU CuTe kernels for transition
_USE_FUSED_QKV_TRIANGLE_ATTENTION = False  # Fused QKV projection for triangle attention
_USE_PARALLEL_TMU = False       # Parallel TMU: both directions read same input z
_USE_TORCH_COMPILE = False      # torch.compile on PairFormer block forward
_USE_PERSISTENT_BUFFER = False  # Pre-allocated GPU memory pool for z/updates
_USE_WARMSTART_RECYCLE = False  # Skip early blocks in later recycling iterations
_USE_GRAPH_BUCKETS = False   # CUDA Graph bucketing for Pairformer blocks
_CONVERGENCE_NORMS = []        # per-block ||Z_out - Z_in||_F for analysis
_GRAPH_BUCKET_SIZES = (128, 256, 384, 512, 768, 1024, 1536, 2048, 4096)
_USE_CUEQ = False            # cuEquivariance exact fused TMU backend
_PAIRFORMER_CUDA_TIME_MS = 0.0  # accumulated GPU time across PairFormerStack calls
_PAIRFORMER_TIMING_BY_SCOPE = {
    "trunk": [],
    "head": [],
    "other": [],
}
_GRAPH_MODE = "per-block"       # "none" | "per-block" | "superblock"
_SUPERBLOCK_SIZE = 4            # K blocks per superblock graph


def _record_pairformer_time(scope: str, elapsed_ms: float) -> None:
    global _PAIRFORMER_CUDA_TIME_MS
    _PAIRFORMER_CUDA_TIME_MS += float(elapsed_ms)
    _PAIRFORMER_TIMING_BY_SCOPE.setdefault(scope, []).append(float(elapsed_ms))


def _summarize_pairformer_calls(calls_ms: list[float]) -> dict:
    total_ms = float(sum(calls_ms))
    first_call_ms = float(calls_ms[0]) if calls_ms else None
    replay_calls = calls_ms[1:]
    replay_total_ms = float(sum(replay_calls))
    replay_avg_ms = replay_total_ms / len(replay_calls) if replay_calls else None
    return {
        "call_count": len(calls_ms),
        "calls_ms": [float(ms) for ms in calls_ms],
        "total_ms": total_ms,
        "total_s": total_ms / 1000.0,
        "first_call_ms": first_call_ms,
        "first_call_s": None if first_call_ms is None else first_call_ms / 1000.0,
        "replay_call_count": len(replay_calls),
        "replay_total_ms": replay_total_ms,
        "replay_total_s": replay_total_ms / 1000.0,
        "replay_avg_ms": replay_avg_ms,
        "replay_avg_s": None if replay_avg_ms is None else replay_avg_ms / 1000.0,
    }


def get_pairformer_timing_summary() -> dict:
    scopes = {
        scope: _summarize_pairformer_calls(calls)
        for scope, calls in _PAIRFORMER_TIMING_BY_SCOPE.items()
    }
    return {
        "pairformer_cuda_time_ms": _PAIRFORMER_CUDA_TIME_MS,
        "pairformer_cuda_time_s": _PAIRFORMER_CUDA_TIME_MS / 1000.0,
        "pairformer_config": {
            "fa4_enabled": _USE_FA4,
            "hodlr_enabled": _USE_COUNT_HODLR,
            "nystrom_enabled": _USE_NYSTROM,
            "sad_hodlr_enabled": _USE_SAD_HODLR,
            "cueq_enabled": _USE_CUEQ,
            "fp8_transition_enabled": _USE_FP8_TRANSITION,
            "cutedsl_transition_enabled": _USE_CUTEDSL_TRANSITION,
            "deepfusion_transition_enabled": _USE_DEEPFUSION_TRANSITION,
            "fused_qkv_triangle_attention_enabled": _USE_FUSED_QKV_TRIANGLE_ATTENTION,
            "parallel_tmu_enabled": _USE_PARALLEL_TMU,
            "torch_compile_enabled": _USE_TORCH_COMPILE,
            "persistent_buffer_enabled": _USE_PERSISTENT_BUFFER,
            "warmstart_recycle_enabled": _USE_WARMSTART_RECYCLE,
            "graph_enabled": _USE_GRAPH_BUCKETS,
            "graph_mode": _GRAPH_MODE,
            "graph_min_tokens": _GRAPH_MIN_TOKENS,
            "graph_max_tokens": _GRAPH_MAX_TOKENS,
            "graph_bucket_sizes": list(_GRAPH_BUCKET_SIZES),
            "superblock_size": _SUPERBLOCK_SIZE,
        },
        "pairformer_scopes": scopes,
        "trunk_pairformer_cuda_ms": scopes["trunk"]["total_ms"],
        "trunk_pairformer_cuda_s": scopes["trunk"]["total_s"],
        "head_pairformer_cuda_ms": scopes["head"]["total_ms"],
        "head_pairformer_cuda_s": scopes["head"]["total_s"],
    }


def get_pairformer_time_ms() -> float:
    return _PAIRFORMER_CUDA_TIME_MS


def reset_pairformer_time() -> None:
    global _PAIRFORMER_CUDA_TIME_MS, _PAIRFORMER_TIMING_BY_SCOPE, _CONVERGENCE_NORMS
    _PAIRFORMER_CUDA_TIME_MS = 0.0
    _PAIRFORMER_TIMING_BY_SCOPE = {
        "trunk": [],
        "head": [],
        "other": [],
    }
    _CONVERGENCE_NORMS = []


def get_convergence_norms() -> list[float]:
    return list(_CONVERGENCE_NORMS)


def _wrap_pairformer_stack_with_scope(module: nn.Module | None, scope: str) -> bool:
    """Install a scope-aware timer around one PairFormerStack instance."""
    if module is None or getattr(module, "_openfoldkernels_timer_scope", None) == scope:
        return False

    import torch

    orig_forward = module.forward

    def _timed_forward(*args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = orig_forward(*args, **kwargs)
        end.record()
        torch.cuda.synchronize()
        _record_pairformer_time(scope, start.elapsed_time(end))
        return out

    module.forward = _timed_forward
    module._openfoldkernels_timer_scope = scope
    return True


def _install_scoped_pairformer_timers(root: nn.Module) -> None:
    """Attach timers to the trunk and confidence-head PairFormer stacks."""
    model = getattr(root, "model", root)
    installed = []

    trunk_stack = getattr(model, "pairformer_stack", None)
    if _wrap_pairformer_stack_with_scope(trunk_stack, "trunk"):
        installed.append("trunk")

    aux_heads = getattr(model, "aux_heads", None)
    pairformer_embedding = getattr(aux_heads, "pairformer_embedding", None)
    head_stack = getattr(pairformer_embedding, "pairformer_stack", None)
    if _wrap_pairformer_stack_with_scope(head_stack, "head"):
        installed.append("head")

    if installed:
        print(f"[openfoldkernels] PairFormer timers installed for: {', '.join(installed)}")


class _PairBlockCuteAdapter(PairformerBlockCute):
    """Wraps PairformerBlockCute to match PairBlock's __init__ / forward API.

    Phase 1 only patches triangle attention (FA4) — TMU stays standard so
    the checkpoint loads cleanly. Call upgrade_tmu() afterwards for HODLR.
    """

    def __init__(
        self,
        c_z: int,
        c_hidden_mul: int,
        c_hidden_pair_att: int,
        no_heads_pair: int,
        transition_type: str,
        transition_n: int,
        pair_dropout: float,
        fuse_projection_weights: bool,
        inf: float,
        linear_init_params: ConfigDict = lin_init.pair_block_init,
    ):
        super().__init__(
            c_z=c_z,
            c_hidden_mul=c_hidden_mul,
            c_hidden_pair_att=c_hidden_pair_att,
            no_heads_pair=no_heads_pair,
            transition_type=transition_type,
            transition_n=transition_n,
            pair_dropout=pair_dropout,
            fuse_projection_weights=fuse_projection_weights,
            inf=inf,
            linear_init_params=linear_init_params,
            use_fa4_triangle_attention=_USE_FA4,
            # TMU intentionally left as standard for checkpoint compatibility.
            use_fast_triangle_multiplication=False,
            use_cutedsl_triangle_multiplication=False,
            use_count_hodlr_triangle_multiplication=False,
            use_fp8_pair_transition=_USE_FP8_TRANSITION,
            use_cutedsl_pair_transition=_USE_CUTEDSL_TRANSITION,
            use_fused_qkv_triangle_attention=_USE_FUSED_QKV_TRIANGLE_ATTENTION,
            use_parallel_tmu=_USE_PARALLEL_TMU,
            use_persistent_buffer=_USE_PERSISTENT_BUFFER,
            use_cueq_triangle_multiplication=_USE_CUEQ,
        )

    # Absorb use_triton_triangle_kernels (not used by our CuTe path).
    def forward(
        self,
        z,
        pair_mask,
        chunk_size=None,
        use_deepspeed_evo_attention: bool = False,
        use_cueq_triangle_kernels: bool = False,
        use_triton_triangle_kernels: bool = False,
        use_lma: bool = False,
        inplace_safe: bool = False,
        _mask_trans: bool = True,
        _attn_chunk_size=None,
    ):
        # Record ||Z_out - Z_in|| for convergence analysis
        if _CONVERGENCE_NORMS is not None:
            z_in = z.clone().detach()
            result = super().forward(
                z=z,
                pair_mask=pair_mask,
                chunk_size=chunk_size,
                use_deepspeed_evo_attention=use_deepspeed_evo_attention,
                use_cueq_triangle_kernels=False,
                use_lma=use_lma,
                inplace_safe=inplace_safe,
                _mask_trans=_mask_trans,
                _attn_chunk_size=_attn_chunk_size,
            )
            update_norm = torch.norm(result - z_in, p='fro').item()
            _CONVERGENCE_NORMS.append(update_norm)
            return result
        # Keep cuEquivariance on the TMU path via module construction while
        # leaving FA4 eligible for triangle attention at runtime.
        return super().forward(
            z=z,
            pair_mask=pair_mask,
            chunk_size=chunk_size,
            use_deepspeed_evo_attention=use_deepspeed_evo_attention,
            use_cueq_triangle_kernels=False,
            use_lma=use_lma,
            inplace_safe=inplace_safe,
            _mask_trans=_mask_trans,
            _attn_chunk_size=_attn_chunk_size,
        )


def upgrade_tmu(root: nn.Module) -> None:
    """Phase 2: swap standard TMU → V2 on every PairBlock in `root`.

    Always upgrades to V2 TMU (for consistency between exact/HODLR runs).
    Passes use_count_hodlr to V2 so the exact fallback path is available.
    Blocks where c_hidden < _SKETCH_RANK are silently skipped (template stack).
    """
    swapped = 0
    skipped = 0
    for name, module in root.named_modules():
        if not isinstance(module, _PairBlockCuteAdapter):
            continue
        c_z = module.tri_mul_out.c_z
        c_hidden = module.tri_mul_out.c_hidden
        # Nyström works regardless of c_hidden vs sketch_rank (spatial, not channel).
        use_hodlr_this = _USE_COUNT_HODLR or _USE_SAD_HODLR  # SAD-HODLR needs HODLR infra
        use_nystrom_this = _USE_NYSTROM
        use_sad_this = _USE_SAD_HODLR

        for attr, cls, seed_offset in [
            ("tri_mul_out", TriangularMultiplicationOutgoingV2, 0),
            ("tri_mul_in",  TriangularMultiplicationIncomingV2,  1),
        ]:
            old = getattr(module, attr)
            new = cls(
                c_z=c_z,
                c_hidden=c_hidden,
                linear_init_params=lin_init.pair_block_init.fused_tri_mul,
                use_count_hodlr=use_hodlr_this,
                sketch_rank=_SKETCH_RANK,
                sketch_seed=42 + seed_offset,
                count_hodlr_block_size=_HODLR_BLOCK,
                count_hodlr_min_tokens=_HODLR_MIN_TOKENS,
                use_nystrom=use_nystrom_this,
                sampling_divisor=_SAMPLING_DIVISOR,
                use_sad_hodlr=use_sad_this,
                sad_dilation=_SAD_DILATION,
                sad_anchor_width=_SAD_ANCHOR_WIDTH,
            ).to(next(old.parameters()).device)
            new.load_from_original(old)
            setattr(module, attr, new)
            swapped += 1

    if _USE_SAD_HODLR:
        mode = f"V2+SAD-HODLR(d={_SAD_DILATION})"
    elif _USE_NYSTROM:
        mode = f"V2+Nyström(div={_SAMPLING_DIVISOR})"
    elif _USE_COUNT_HODLR:
        mode = "V2+HODLR (CountSketch channels)"
    else:
        mode = "V2 (exact BMM)"
    exact_blocks = skipped if _USE_COUNT_HODLR else 0
    print(
        f"[openfoldkernels] TMU upgrade: {swapped} → {mode}, "
        f"{exact_blocks} exact (c_hidden≤sketch_rank={_SKETCH_RANK})"
    )


def _patch_inference_runner() -> None:
    """Wrap InferenceExperimentRunner.setup to call upgrade_tmu and
    upgrade_fp8_transitions after checkpoint load."""
    from openfold3.entry_points.experiment_runner import InferenceExperimentRunner

    _orig_setup = InferenceExperimentRunner.setup

    def _patched_setup(self):
        _orig_setup(self)
        reset_pairformer_time()
        upgrade_tmu(self.lightning_module)
        _install_scoped_pairformer_timers(self.lightning_module)
        if _USE_TORCH_COMPILE:
            _patch_pairformer_for_torch_compile(self.lightning_module)
        if _USE_FP8_TRANSITION:
            # Calibrate FP8 scales AFTER checkpoint load (uses real weights).
            from precision_policy import get_precision_policy
            policy = get_precision_policy()
            n = policy.calibrate_module(self.lightning_module.model)
            print(f"[openfoldkernels] FP8 calibrated {n} linear layers")

    InferenceExperimentRunner.setup = _patched_setup


# ── torch.compile on PairFormer block forward ────────────────────────────
def _patch_pairformer_for_torch_compile(root: torch.nn.Module) -> None:
    """Apply torch.compile to trunk PairFormer blocks only.

    The head stack is excluded to avoid per-run JIT compilation overhead
    on its differently-shaped inputs.
    """
    import torch

    model = getattr(root, "model", root)
    trunk_stack = getattr(model, "pairformer_stack", None)
    if trunk_stack is None:
        print("[openfoldkernels] torch.compile: trunk not found, skipping")
        return

    from pairformer_cute import PairformerBlockCute

    compiled = 0
    for block in trunk_stack.blocks:
        if isinstance(block, PairformerBlockCute):
            _orig = block.forward

            def _make_compiled(orig_fn):
                @torch.compile(mode="default")
                def _compiled_forward(self, z, pair_mask, **kwargs):
                    return orig_fn(self, z, pair_mask, **kwargs)
                return _compiled_forward

            block.forward = _make_compiled(_orig)
            compiled += 1

    print(f"[openfoldkernels] torch.compile ENABLED on {compiled} trunk PairFormer blocks "
          f"(head excluded, mode=default, first call will JIT-compile)")


def _patch_pairformer_block_for_torch_compile() -> None:
    """Wrap PairformerBlockCute.forward with torch.compile globally.

    torch.compile traces each block's forward pass and fuses elementwise
    operations between custom CUDA kernels (CUEQ, FA4). The first call
    triggers compilation per unique input shape; subsequent calls are fast.
    """
    import torch

    from pairformer_cute import PairformerBlockCute

    _orig_forward = PairformerBlockCute.forward

    @torch.compile(mode="default")
    def _compiled_forward(self, z, pair_mask, **kwargs):
        return _orig_forward(self, z, pair_mask, **kwargs)

    PairformerBlockCute.forward = _compiled_forward
    print("[openfoldkernels] torch.compile ENABLED on PairformerBlockCute.forward "
          "(mode=default, first call per shape will JIT-compile)")


# ── Warm-start recycling ─────────────────────────────────────────────────
def _apply_warmstart_recycling(root: torch.nn.Module) -> None:
    """Skip early blocks in later recycling iterations (trunk only)."""
    model = getattr(root, "model", root)
    trunk_stack = getattr(model, "pairformer_stack", None)
    if trunk_stack is not None:
        trunk_stack._warmstart_enabled = True
        print("[openfoldkernels] Warm-start enabled on trunk PairFormerStack "
              f"({len(trunk_stack.blocks)} blocks)")


# ── FP8 upgrade: monkey-patch linear layers AFTER checkpoint load ───────────
def _upgrade_fp8_transitions(root: torch.nn.Module) -> None:
    """Phase 2b: monkey-patch pair and single transition linear layers to FP8.

    Does NOT replace nn.Modules — only replaces each linear layer's forward()
    with an FP8-accelerated version.  State dict keys stay identical so
    checkpoint loading succeeds cleanly.
    """
    import torch
    from openfold3.core.model.layers.transition import Transition
    try:
        from precision_policy import _linear_fp8, get_precision_policy
    except ImportError:
        print("[openfoldkernels] FP8 upgrade: precision_policy not available, skipping")
        return

    policy = get_precision_policy()
    if not policy.fp8_enabled:
        print("[openfoldkernels] FP8 upgrade: policy not fp8_enabled, skipping")
        return

    patched = 0
    for name, module in root.named_modules():
        if not isinstance(module, Transition):
            continue

        # Patch pair_transition linear layers (inside transition_mlp / swiglu)
        for attr in dir(module):
            if attr.startswith('_'):
                continue
            try:
                sub = getattr(module, attr)
            except Exception:
                continue
            if isinstance(sub, torch.nn.Linear):
                _orig_fwd = sub.forward

                def _make_fp8_forward(lin, orig_fwd):
                    def _fp8_fwd(x):
                        with policy.transition_fp8_context():
                            return _linear_fp8(
                                x, lin.weight, lin.bias,
                                accumulate_dtype=policy.accumulate_dtype,
                            )
                    return _fp8_fwd

                sub.forward = _make_fp8_forward(sub, _orig_fwd)
                patched += 1

        # Also recurse into sub-modules for SwiGLU's internal linear layers
        for child_name, child in module.named_children():
            for sub_attr in dir(child):
                if sub_attr.startswith('_'):
                    continue
                try:
                    sub = getattr(child, sub_attr)
                except Exception:
                    continue
                if isinstance(sub, torch.nn.Linear):
                    _orig_fwd = sub.forward
                    def _make_fp8_forward(lin, orig_fwd):
                        def _fp8_fwd(x):
                            with policy.transition_fp8_context():
                                return _linear_fp8(
                                    x, lin.weight, lin.bias,
                                    accumulate_dtype=policy.accumulate_dtype,
                                )
                        return _fp8_fwd
                    sub.forward = _make_fp8_forward(sub, _orig_fwd)
                    patched += 1

    print(f"[openfoldkernels] FP8 upgrade: {patched} linear layers → FP8 (key-safe)")


# ══════════════════════════════════════════════════════════════════════════════
# CUDA Graph capture — per-block (48 individual graphs)
# ══════════════════════════════════════════════════════════════════════════════
_GRAPH_MGR = None               # GraphBucketManager, keyed by (N, block_idx)
_GRAPH_MIN_TOKENS = 128         # Only capture for N >= this (tiny N not worth it)
_GRAPH_MAX_TOKENS = 384         # Skip for N > this (OOM risk: each graph holds
                                # intermediates permanently; 48 blocks × 4 cycles
                                # at N=587 = 68 GiB in private pools)


def _patch_pairformer_stack_for_graph_buckets() -> None:
    """Patch each PairformerBlockCute.forward with per-block CUDA Graph replay.

    Captures one graph per block (×48 max) only when N is in [MIN, MAX].
    Outside that range (or on OOM): silently falls back to eager.
    """
    global _GRAPH_MGR
    import torch
    try:
        from graph_buckets import GraphBucketManager
    except ImportError:
        print("[openfoldkernels] graph_buckets not importable, graph bucketing DISABLED")
        return

    from pairformer_cute import PairformerBlockCute

    _orig_block_forward = PairformerBlockCute.forward

    def _make_graph_forward(orig_forward):
        def _graph_block_forward(self, z, pair_mask, **kwargs):
            N = int(z.shape[-2])
            bid = getattr(self, '_graph_bid', id(self))
            owner_id = getattr(self, '_graph_owner_id', id(self))
            leading_shape = tuple(int(dim) for dim in z.shape[:-3])
            key = ("perblock", owner_id, bid, leading_shape, N)

            # ── Skip if N outside capture range ───────────────────────
            if N < _GRAPH_MIN_TOKENS or N > _GRAPH_MAX_TOKENS:
                return orig_forward(self, z, pair_mask, **kwargs)

            # ── Replay path ──────────────────────────────────────────
            if _GRAPH_MGR is not None and _GRAPH_MGR.has_bucket(key):
                try:
                    return _GRAPH_MGR.replay(key, z=z, pair_mask=pair_mask)
                except RuntimeError:
                    _GRAPH_MGR._entries.pop(key, None)  # purge broken graph

            # ── Eager path ───────────────────────────────────────────
            result = orig_forward(self, z, pair_mask, **kwargs)

            # ── Capture (one-time per block per N) ───────────────────
            if _GRAPH_MGR is not None and not _GRAPH_MGR.has_bucket(key):
                try:
                    def _capture_fn(z, pair_mask):
                        return orig_forward(self, z, pair_mask, **kwargs)

                    _GRAPH_MGR.capture_for_module(
                        bucket_N=key,
                        forward_fn=_capture_fn,
                        example_kwargs={
                            "z": z.clone(),
                            "pair_mask": pair_mask.clone(),
                        },
                        warmup_iters=0,
                        output_is_tuple=False,
                    )
                    # Quick test-replay to verify
                    _GRAPH_MGR.replay(key, z=z.clone(), pair_mask=pair_mask.clone())
                    torch.cuda.synchronize()
                except (RuntimeError, torch.OutOfMemoryError):
                    _GRAPH_MGR._entries.pop(key, None)
                    torch.cuda.empty_cache()

            return result
        return _graph_block_forward

    PairformerBlockCute.forward = _make_graph_forward(_orig_block_forward)

    # ── Set block indices for stable graph keys ───────────────────────
    import openfold3.core.model.latent.pairformer as _pf
    _orig_pfs_init = _pf.PairFormerStack.__init__

    def _patched_pfs_init_for_graph(self, *args, **kwargs):
        _orig_pfs_init(self, *args, **kwargs)
        owner_id = id(self)
        for i, block in enumerate(self.blocks):
            if isinstance(block, PairformerBlockCute):
                block._graph_bid = i
                block._graph_owner_id = owner_id

    _pf.PairFormerStack.__init__ = _patched_pfs_init_for_graph

    print(f"[openfoldkernels] Per-block CUDA Graph capture ENABLED "
          f"(range: {_GRAPH_MIN_TOKENS}–{_GRAPH_MAX_TOKENS} tokens)")


def _patch_pairformer_stack_for_superblock_graph(superblock_size: int = 4) -> None:
    """Patch PairFormerStack.forward with superblock CUDA Graph execution.

    Unlike the per-block path which patches each ``PairformerBlockCute.forward``
    individually, this patches the **entire** ``PairFormerStack.forward`` so
    that groups of K consecutive ``PairFormerBlock`` calls are captured as a
    single CUDA Graph.  This reduces the number of private CUDA memory pools
    from 48 (per-block) to 48 / K (superblock), directly addressing the
    allocator-fragmentation pathology observed at N ≥ 1024.

    The patched forward handles:
      - bucket routing + padding / unpadding
      - first-call capture of each superblock
      - replay on subsequent calls
    """
    global _GRAPH_MGR
    import torch
    try:
        from graph_buckets import pad_single_to_bucket, pad_to_bucket
    except ImportError:
        print("[openfoldkernels] graph_buckets helpers not importable, "
              "superblock graph DISABLED")
        return

    from openfold3.core.model.latent.pairformer import PairFormerStack as _PFS

    _orig_pfs_forward = _PFS.forward  # captured before we replace it

    def _superblock_pfs_forward(self, s, z, single_mask, pair_mask, *args, **kwargs):
        N = int(z.shape[-2])
        total_blocks = len(self.blocks)
        owner_id = id(self)
        leading_shape = tuple(int(dim) for dim in s.shape[:-2])

        # ── Bucket routing + padding ───────────────────────────────
        if _GRAPH_MGR is not None:
            bucket_N = _GRAPH_MGR.route(N)
        else:
            bucket_N = N

        if bucket_N > N:
            s, single_mask_padded = pad_single_to_bucket(s, single_mask, bucket_N)
            z, pair_mask_padded = pad_to_bucket(z, single_mask, bucket_N)
        else:
            single_mask_padded = single_mask
            pair_mask_padded = pair_mask

        # ── Execute in superblocks ──────────────────────────────────
        for start_idx in range(0, total_blocks, superblock_size):
            end_idx = min(start_idx + superblock_size, total_blocks)
            key = ("superblock", owner_id, leading_shape, bucket_N, start_idx, end_idx)

            # Replay if already captured ──────────────────────
            if _GRAPH_MGR is not None and _GRAPH_MGR.has_bucket(key):
                s, z = _GRAPH_MGR.replay(
                    key,
                    s=s,
                    z=z,
                    single_mask=single_mask_padded,
                    pair_mask=pair_mask_padded,
                )
                continue

            # Eager execution ──────────────────────────────────
            super_blocks = self.blocks[start_idx:end_idx]
            for block in super_blocks:
                s, z = block(
                    s=s,
                    z=z,
                    single_mask=single_mask_padded,
                    pair_mask=pair_mask_padded,
                )

            # Capture graph on first pass ──────────────────────
            if _GRAPH_MGR is not None and not _GRAPH_MGR.has_bucket(key):
                try:
                    _GRAPH_MGR.capture_for_pairformer_superblock(
                        bucket_N=key,
                        blocks=list(super_blocks),
                        c_s=int(s.shape[-1]),
                        c_z=int(z.shape[-1]),
                        leading_shape=leading_shape,
                    )
                    # Quick test-replay to validate the capture
                    _GRAPH_MGR.replay(
                        key,
                        s=s.clone(),
                        z=z.clone(),
                        single_mask=single_mask_padded.clone(),
                        pair_mask=pair_mask_padded.clone(),
                    )
                    torch.cuda.synchronize()
                except (RuntimeError, torch.OutOfMemoryError):
                    _GRAPH_MGR._entries.pop(key, None)
                    torch.cuda.empty_cache()

        # ── Unpad outputs ─────────────────────────────────────────
        if bucket_N > N:
            s = s[..., :N, :]
            z = z[..., :N, :N, :]

        return s, z

    _PFS.forward = _superblock_pfs_forward

    print(f"[openfoldkernels] Superblock CUDA Graph capture ENABLED "
          f"(size={superblock_size}, "
          f"buckets={_GRAPH_MGR.buckets if _GRAPH_MGR else 'none'})")


def _patch_pairformer_block_for_fp8() -> None:
    """Monkey-patch openfold3 transition layers to use FP8 GEMMs in-place.

    Instead of replacing entire modules (which breaks state-dict key names),
    we patch the _transition() methods of SwiGLUTransition and ReLUTransition
    so the linear layers use FP8 when the precision policy says so.

    The module structure, parameter names, and state-dict keys are identical
    to the original — checkpoint loading works without modification.
    """
    import torch.nn.functional as F
    try:
        from precision_policy import get_precision_policy, _linear_fp8
    except ImportError:
        print("[openfoldkernels] precision_policy not importable, FP8 transitions DISABLED")
        return

    # ── Patch SwiGLUTransition._transition ──────────────────────────────
    from openfold3.core.model.layers.transition import SwiGLUTransition as _SwGLU
    _orig_swiglu_transition = _SwGLU._transition

    def _fp8_swiglu_transition(self, x, mask=None):
        policy = get_precision_policy()
        if not policy.fp8_enabled:
            return _orig_swiglu_transition(self, x, mask=mask)

        x = self.layer_norm(x)
        with policy.transition_fp8_context():
            x_a = _linear_fp8(x, self.swiglu.linear_a.weight, self.swiglu.linear_a.bias,
                              accumulate_dtype=policy.accumulate_dtype)
            x_b = _linear_fp8(x, self.swiglu.linear_b.weight, self.swiglu.linear_b.bias,
                              accumulate_dtype=policy.accumulate_dtype)
            x = F.silu(x_a) * x_b
            x = _linear_fp8(x, self.linear_out.weight, self.linear_out.bias,
                            accumulate_dtype=policy.accumulate_dtype)
        if mask is not None:
            x = x * mask
        return x

    _SwGLU._transition = _fp8_swiglu_transition

    # ── Patch ReLUTransition._transition ────────────────────────────────
    try:
        from openfold3.core.model.layers.transition import ReLUTransition as _ReLU
        _orig_relu_transition = _ReLU._transition

        def _fp8_relu_transition(self, x, mask=None):
            policy = get_precision_policy()
            if not policy.fp8_enabled:
                return _orig_relu_transition(self, x, mask=mask)

            x = self.layer_norm(x)
            linear_in = self.transition_mlp.layers[0][0]
            linear_out = self.transition_mlp.linear_out
            with policy.transition_fp8_context():
                x = _linear_fp8(x, linear_in.weight, linear_in.bias,
                                accumulate_dtype=policy.accumulate_dtype)
                x = F.relu(x)
                x = _linear_fp8(x, linear_out.weight, linear_out.bias,
                                accumulate_dtype=policy.accumulate_dtype)
            if mask is not None:
                x = x * mask
            return x

        _ReLU._transition = _fp8_relu_transition
    except ImportError:
        pass  # ReLUTransition may not exist in all configurations

    print("[openfoldkernels] Transition layers → FP8 GEMM patched (in-place, no state-dict changes)")


def _patch_pairformer_stack_init() -> None:
    """Monkey-patch PairFormerStack.__init__ to set TMU layer indices after construction.

    After the original __init__ creates all PairFormer blocks, we iterate
    over self.blocks and call set_tmu_layer_indices() on each block so the
    SAD-HODLR TMUs know their position in the stack for depth-gating and
    stride offset cycling.
    """
    import openfold3.core.model.latent.pairformer as _pf

    _original_pfs_init = _pf.PairFormerStack.__init__

    def _patched_pfs_init(self, *args, **kwargs):
        _original_pfs_init(self, *args, **kwargs)
        total = len(self.blocks)
        for i, block in enumerate(self.blocks):
            if hasattr(block, 'set_tmu_layer_indices'):
                block.set_tmu_layer_indices(block_idx=i, total_blocks=total)

    _pf.PairFormerStack.__init__ = _patched_pfs_init


def apply(
    use_fa4: bool = True,
    use_count_hodlr: bool = False,
    sketch_rank: int = 128,
    hodlr_block: int = 128,
    hodlr_min_tokens: int = 512,
    use_nystrom: bool = False,
    sampling_divisor: int = 3,
    use_sad_hodlr: bool = False,
    sad_dilation: int = 4,
    sad_anchor_width: int = 16,
    use_fp8_transition: bool = False,
    use_cutedsl_transition: bool = False,
    use_deepfusion_transition: bool = False,
    use_fused_qkv_triangle_attention: bool = False,
    use_parallel_tmu: bool = False,
    use_torch_compile: bool = False,
    use_persistent_buffer: bool = False,
    use_warmstart_recycle: bool = False,
    use_graph_buckets: bool = False,
    graph_bucket_sizes: tuple = (128, 256, 384, 512, 768, 1024, 1536, 2048, 4096),
    graph_min_tokens: int = 128,
    graph_max_tokens: int = 384,
    graph_mode: str = "per-block",
    superblock_size: int = 4,
    use_cueq: bool = False,
) -> None:
    """Phase 1: patch PairBlock for FA4 attention, and queue TMU upgrade.

    Must be called before any openfold3 model modules are instantiated.

    Args:
        graph_mode:
            ``"none"`` — no graph capture.
            ``"per-block"`` — capture one graph per PairformerBlockCute
            (48 graphs).  Best for N ≤ 384.
            ``"superblock"`` — capture K consecutive PairFormerBlocks as
            one graph (48 / K graphs).  Reduces private-pool count for
            larger N.  Requires ``superblock_size``.
        superblock_size:
            Number of PairFormerBlocks per superblock graph (default 4).
    """
    global _USE_FA4, _USE_COUNT_HODLR, _SKETCH_RANK, _HODLR_BLOCK, _HODLR_MIN_TOKENS
    global _USE_NYSTROM, _SAMPLING_DIVISOR
    global _USE_SAD_HODLR, _SAD_DILATION, _SAD_ANCHOR_WIDTH
    global _USE_FP8_TRANSITION, _USE_CUTEDSL_TRANSITION, _USE_DEEPFUSION_TRANSITION, _USE_FUSED_QKV_TRIANGLE_ATTENTION, _USE_PARALLEL_TMU, _USE_TORCH_COMPILE, _USE_PERSISTENT_BUFFER, _USE_WARMSTART_RECYCLE, _USE_GRAPH_BUCKETS, _GRAPH_BUCKET_SIZES
    global _GRAPH_MIN_TOKENS, _GRAPH_MAX_TOKENS
    global _GRAPH_MODE, _SUPERBLOCK_SIZE
    global _USE_CUEQ
    _USE_FA4 = use_fa4
    _USE_COUNT_HODLR = use_count_hodlr
    _SKETCH_RANK = sketch_rank
    _HODLR_BLOCK = hodlr_block
    _HODLR_MIN_TOKENS = hodlr_min_tokens
    _USE_NYSTROM = use_nystrom
    _SAMPLING_DIVISOR = sampling_divisor
    _USE_SAD_HODLR = use_sad_hodlr
    _SAD_DILATION = sad_dilation
    _SAD_ANCHOR_WIDTH = sad_anchor_width
    _USE_FP8_TRANSITION = use_fp8_transition
    _USE_CUTEDSL_TRANSITION = use_cutedsl_transition
    _USE_DEEPFUSION_TRANSITION = use_deepfusion_transition
    _USE_FUSED_QKV_TRIANGLE_ATTENTION = use_fused_qkv_triangle_attention
    _USE_PARALLEL_TMU = use_parallel_tmu
    _USE_TORCH_COMPILE = use_torch_compile
    _USE_PERSISTENT_BUFFER = use_persistent_buffer
    _USE_WARMSTART_RECYCLE = use_warmstart_recycle
    _USE_GRAPH_BUCKETS = use_graph_buckets
    _GRAPH_BUCKET_SIZES = graph_bucket_sizes
    _GRAPH_MIN_TOKENS = graph_min_tokens
    _GRAPH_MAX_TOKENS = graph_max_tokens
    _GRAPH_MODE = graph_mode
    _SUPERBLOCK_SIZE = superblock_size
    _USE_CUEQ = use_cueq

    # ── Initialize precision policy ──────────────────────────────────────
    if use_fp8_transition:
        import torch
        try:
            from precision_policy import PrecisionPolicy, set_precision_policy
            policy = PrecisionPolicy(
                use_fp8_transition=True,
                default_dtype=torch.bfloat16,
                accumulate_dtype=torch.float32,
            )
            set_precision_policy(policy)
            warnings_list = policy.validate()
            for w in warnings_list:
                print(f"[openfoldkernels] PrecisionPolicy warning: {w}")
            print(f"[openfoldkernels] PrecisionPolicy: FP8 transitions ENABLED "
                  f"(fp8_dtype={policy.fp8_dtype}, accumulate={policy.accumulate_dtype})")
        except ImportError:
            _USE_FP8_TRANSITION = False
            print("[openfoldkernels] PrecisionPolicy: not available, FP8 transitions DISABLED")

    # ── Initialize GraphBucketManager ────────────────────────────────────
    global _GRAPH_MGR
    graph_active = use_graph_buckets and (graph_mode != "none")
    if graph_active:
        try:
            from graph_buckets import GraphBucketManager
            _GRAPH_MGR = GraphBucketManager(buckets=list(graph_bucket_sizes))
            print(f"[openfoldkernels] GraphBucketManager initialized: "
                  f"buckets={_GRAPH_MGR.buckets}")
        except ImportError:
            _GRAPH_MGR = None
            graph_active = False
            print("[openfoldkernels] graph_buckets not importable, graph bucketing DISABLED")
    else:
        _GRAPH_MGR = None

    import openfold3.core.model.latent.base_blocks as _bb
    import openfold3.core.model.latent.pairformer as _pf
    import openfold3.core.model.latent.base_stacks as _bs
    import openfold3.core.model.latent.evoformer as _evo

    _bb.PairBlock = _PairBlockCuteAdapter
    _pf.PairBlock = _PairBlockCuteAdapter
    _bs.PairBlock = _PairBlockCuteAdapter
    _evo.PairBlock = _PairBlockCuteAdapter

    _patch_inference_runner()

    # ── CUDA Graph capture — dispatch on graph_mode ──────────────────────
    # Placed AFTER _patch_inference_runner so model setup can later wrap
    # the resolved PairFormerStack.forward with scope-aware timers.
    if graph_active and _GRAPH_MGR is not None:
        if graph_mode == "superblock":
            _patch_pairformer_stack_for_superblock_graph(superblock_size)
        elif graph_mode == "per-block":
            _patch_pairformer_stack_for_graph_buckets()
        # graph_mode == "none": manager exists but no capture (e.g. pool queries)

    # ── Patch PairFormerStack.__init__ to auto-set TMU layer indices ────
    if use_sad_hodlr:
        _patch_pairformer_stack_init()

    # ── Warm-start recycling (must be before model construction) ────────
    if use_warmstart_recycle:
        from recycle_pipeline import apply_warmstart_recycling
        import os
        schedule_str = os.environ.get("OF3_WARMSTART_SCHEDULE", "0,12,24,24")
        schedule = tuple(int(x.strip()) for x in schedule_str.split(","))
        apply_warmstart_recycling(skip_schedule=schedule)
    # ── Patch PairformerBlock for FP8 single-transition ──────────────────
    if use_fp8_transition:
        _patch_pairformer_block_for_fp8()
    if use_sad_hodlr:
        mode = f"V2+SAD-HODLR(d={sad_dilation}, anchors={sad_anchor_width})"
    elif use_nystrom:
        mode = f"V2+Nyström(div={sampling_divisor})"
    elif use_count_hodlr:
        mode = "V2+HODLR (CountSketch channels)"
    else:
        mode = "V2 (exact BMM)"
    fp8_str = "+FP8-transition" if use_fp8_transition else ""
    cutedsl_str = "+CuTeDSL-transition" if use_cutedsl_transition else ""
    deepfusion_str = "+DeepFusion" if use_deepfusion_transition else ""
    fused_qkv_str = "+FusedQKV-triatt" if use_fused_qkv_triangle_attention else ""
    parallel_tmu_str = "+ParallelTMU" if use_parallel_tmu else ""
    compile_str = "+torch.compile" if use_torch_compile else ""
    persbuf_str = "+PersistentBuf" if use_persistent_buffer else ""
    warmstart_str = "+WarmStart" if use_warmstart_recycle else ""
    cueq_str = "+cuEquivariance" if use_cueq else ""
    graph_str = ""
    if graph_active and _GRAPH_MGR is not None:
        if graph_mode == "superblock":
            graph_str = f"+SuperblockGraph(K={superblock_size})"
        else:
            graph_str = f"+GraphBuckets(N={graph_min_tokens}..{graph_max_tokens})"
    print(
        f"[openfoldkernels] PairBlock → FA4 attention patched. "
        f"TMU → {mode}{fp8_str}{cutedsl_str}{deepfusion_str}{fused_qkv_str}{parallel_tmu_str}{compile_str}{persbuf_str}{warmstart_str}{cueq_str}{graph_str} "
        f"(activates HODLR when N_tokens >= {hodlr_min_tokens})"
    )
