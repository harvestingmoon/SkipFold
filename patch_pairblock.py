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
        return super().forward(
            z=z,
            pair_mask=pair_mask,
            chunk_size=chunk_size,
            use_deepspeed_evo_attention=use_deepspeed_evo_attention,
            use_cueq_triangle_kernels=use_cueq_triangle_kernels,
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
        # If sketch_rank >= c_hidden, no compression is possible — use exact V2
        use_hodlr_this = _USE_COUNT_HODLR and (c_hidden > _SKETCH_RANK)
        if _USE_COUNT_HODLR and c_hidden <= _SKETCH_RANK:
            skipped += 1  # no compression, using V2 exact (not skipped, just exact)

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
                use_nystrom=_USE_NYSTROM,
                sampling_divisor=_SAMPLING_DIVISOR,
            ).to(next(old.parameters()).device)
            new.load_from_original(old)
            setattr(module, attr, new)
            swapped += 1

    if _USE_NYSTROM:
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
    """Wrap InferenceExperimentRunner.setup to call upgrade_tmu after load."""
    from openfold3.entry_points.experiment_runner import InferenceExperimentRunner

    _orig_setup = InferenceExperimentRunner.setup

    def _patched_setup(self):
        _orig_setup(self)
        upgrade_tmu(self.lightning_module)

    InferenceExperimentRunner.setup = _patched_setup


def apply(
    use_fa4: bool = True,
    use_count_hodlr: bool = False,
    sketch_rank: int = 128,
    hodlr_block: int = 128,
    hodlr_min_tokens: int = 512,
    use_nystrom: bool = False,
    sampling_divisor: int = 3,
) -> None:
    """Phase 1: patch PairBlock for FA4 attention, and queue TMU upgrade.

    Must be called before any openfold3 model modules are instantiated.
    """
    global _USE_FA4, _USE_COUNT_HODLR, _SKETCH_RANK, _HODLR_BLOCK, _HODLR_MIN_TOKENS, _USE_NYSTROM, _SAMPLING_DIVISOR
    _USE_FA4 = use_fa4
    _USE_COUNT_HODLR = use_count_hodlr
    _SKETCH_RANK = sketch_rank
    _HODLR_BLOCK = hodlr_block
    _HODLR_MIN_TOKENS = hodlr_min_tokens
    _USE_NYSTROM = use_nystrom
    _SAMPLING_DIVISOR = sampling_divisor

    import openfold3.core.model.latent.base_blocks as _bb
    import openfold3.core.model.latent.pairformer as _pf
    import openfold3.core.model.latent.base_stacks as _bs
    import openfold3.core.model.latent.evoformer as _evo

    _bb.PairBlock = _PairBlockCuteAdapter
    _pf.PairBlock = _PairBlockCuteAdapter
    _bs.PairBlock = _PairBlockCuteAdapter
    _evo.PairBlock = _PairBlockCuteAdapter

    _patch_inference_runner()

    if use_nystrom:
        mode = f"V2+Nyström(div={sampling_divisor})"
    elif use_count_hodlr:
        mode = "V2+HODLR (CountSketch channels)"
    else:
        mode = "V2 (exact BMM)"
    print(
        f"[openfoldkernels] PairBlock → FA4 attention patched. "
        f"TMU → {mode} (activates HODLR when N_tokens >= {hodlr_min_tokens})"
    )
