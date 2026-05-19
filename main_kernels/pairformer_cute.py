"""Local Pairformer block components with FA4 triangle-attention support.

Features:
- FA4-accelerated triangle attention (flash attention 4)
- Fast triangle multiplicative updates (fused projections + batched GEMM)
- CuTeDSL GEMM backend for triangle multiplication (SM80+)
- **NEW**: CountSketch TMU for O(N^2 * r) complexity reduction (SM90+, H100)
  * Reduces O(N^3) → O(N^2 * 128) using randomized sketching
  * Fully fused CuTe kernel with TMA/WGMMA pipeline
  * ~4-10x speedup on large pair representations (N >= 256)
- Optimized pair transitions with CuTeDSL linear layers
- **NEW**: FP8 transition GEMMs with BF16 module boundaries (SM90+, H100)
  * Only transition (feed-forward) GEMMs use FP8
  * TMU, attention, LayerNorm, activations, residuals stay in BF16
"""

from __future__ import annotations

import torch
import torch.nn as nn
from ml_collections import ConfigDict

import openfold3.core.config.default_linear_init_config as lin_init
from openfold3.core.model.layers.transition import ReLUTransition, SwiGLUTransition
from openfold3.core.model.layers.triangular_multiplicative_update import (
    FusedTriangleMultiplicationIncoming,
    FusedTriangleMultiplicationOutgoing,
    TriangleMultiplicationIncoming,
    TriangleMultiplicationOutgoing,
)
from openfold3.core.model.primitives import DropoutRowwise
from openfold3.core.utils.tensor_utils import add
from triangular_attention_cute import (
    TriangleAttentionCuteStartingNode,
)
from transition_cute_v2 import ReLUTransitionV2, SwiGLUTransitionV2
from triangular_multiplicative_update_v2 import (
    TriangularMultiplicationIncomingV2,
    TriangularMultiplicationOutgoingV2,
)


class PairformerBlockCute(nn.Module):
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
        use_fa4_triangle_attention: bool = True,
        use_fast_triangle_multiplication: bool = False,
        use_cutedsl_triangle_multiplication: bool = False,
        use_cutedsl_pair_transition: bool = False,
        use_fp8_pair_transition: bool = False,
        use_fused_qkv_triangle_attention: bool = False,
        # Count-HODLR parameters
        use_count_hodlr_triangle_multiplication: bool = False,
        triangle_sketch_rank: int = 128,
        triangle_sketch_seed: int = 42,
        triangle_count_hodlr_block_size: int = 128,
        triangle_count_hodlr_min_tokens: int = 512,
        # Nyström parameters (spatial index sampling)
        use_nystrom_triangle_multiplication: bool = False,
        triangle_sampling_divisor: int = 3,
        # SAD-HODLR parameters (shifted anchor-dilated)
        use_sad_hodlr_triangle_multiplication: bool = False,
        triangle_sad_dilation: int = 4,
        triangle_sad_anchor_width: int = 16,
        # cuEquivariance exact fused TMU backend
        use_cueq_triangle_multiplication: bool = False,
        # Parallel TMU: both TMUs read the same input z (not sequential)
        use_parallel_tmu: bool = False,
        # Persistent pair buffer: pre-allocate and reuse GPU memory
        use_persistent_buffer: bool = False,
    ):
        super().__init__()

        self.use_fast_triangle_multiplication = use_fast_triangle_multiplication
        self.use_count_hodlr_triangle_multiplication = use_count_hodlr_triangle_multiplication
        self.use_parallel_tmu = use_parallel_tmu
        self.use_persistent_buffer = use_persistent_buffer

        if self.use_fast_triangle_multiplication:
            self.tri_mul_out = TriangularMultiplicationOutgoingV2(
                c_z,
                c_hidden_mul,
                linear_init_params=linear_init_params.fused_tri_mul,
                use_cutedsl_bmm=use_cutedsl_triangle_multiplication,
                use_count_hodlr=use_count_hodlr_triangle_multiplication,
                sketch_rank=triangle_sketch_rank,
                sketch_seed=triangle_sketch_seed,
                count_hodlr_block_size=triangle_count_hodlr_block_size,
                count_hodlr_min_tokens=triangle_count_hodlr_min_tokens,
                use_nystrom=use_nystrom_triangle_multiplication,
                sampling_divisor=triangle_sampling_divisor,
                use_sad_hodlr=use_sad_hodlr_triangle_multiplication,
                sad_dilation=triangle_sad_dilation,
                sad_anchor_width=triangle_sad_anchor_width,
                use_cueq=use_cueq_triangle_multiplication,
            )
            self.tri_mul_in = TriangularMultiplicationIncomingV2(
                c_z,
                c_hidden_mul,
                linear_init_params=linear_init_params.fused_tri_mul,
                use_cutedsl_bmm=use_cutedsl_triangle_multiplication,
                use_count_hodlr=use_count_hodlr_triangle_multiplication,
                sketch_rank=triangle_sketch_rank,
                sketch_seed=triangle_sketch_seed + 1,
                count_hodlr_block_size=triangle_count_hodlr_block_size,
                count_hodlr_min_tokens=triangle_count_hodlr_min_tokens,
                use_nystrom=use_nystrom_triangle_multiplication,
                sampling_divisor=triangle_sampling_divisor,
                use_sad_hodlr=use_sad_hodlr_triangle_multiplication,
                sad_dilation=triangle_sad_dilation,
                sad_anchor_width=triangle_sad_anchor_width,
                use_cueq=use_cueq_triangle_multiplication,
            )
        elif fuse_projection_weights:
            self.tri_mul_out = FusedTriangleMultiplicationOutgoing(
                c_z, c_hidden_mul, linear_init_params=linear_init_params.fused_tri_mul
            )
            self.tri_mul_in = FusedTriangleMultiplicationIncoming(
                c_z, c_hidden_mul, linear_init_params=linear_init_params.fused_tri_mul
            )
        else:
            self.tri_mul_out = TriangleMultiplicationOutgoing(
                c_z, c_hidden_mul, linear_init_params=linear_init_params.tri_mul
            )
            self.tri_mul_in = TriangleMultiplicationIncoming(
                c_z, c_hidden_mul, linear_init_params=linear_init_params.tri_mul
            )

        self.tri_att_start = TriangleAttentionCuteStartingNode(
            c_z,
            c_hidden_pair_att,
            no_heads_pair,
            inf=inf,
            linear_init_params=linear_init_params.tri_att,
            use_fa4=use_fa4_triangle_attention,
            use_fused_qkv=use_fused_qkv_triangle_attention,
        )
        self.tri_att_end = TriangleAttentionCuteStartingNode(
            c_z,
            c_hidden_pair_att,
            no_heads_pair,
            inf=inf,
            linear_init_params=linear_init_params.tri_att,
            use_fa4=use_fa4_triangle_attention,
            use_fused_qkv=use_fused_qkv_triangle_attention,
        )

        if transition_type == "relu":
            if use_cutedsl_pair_transition or use_fp8_pair_transition:
                self.pair_transition = ReLUTransitionV2(
                    c_in=c_z,
                    n=transition_n,
                    linear_init_params=linear_init_params.pair_transition.relu,
                    use_cutedsl_linear=use_cutedsl_pair_transition,
                    use_fp8_linear=use_fp8_pair_transition,
                )
            else:
                self.pair_transition = ReLUTransition(
                    c_in=c_z,
                    n=transition_n,
                    linear_init_params=linear_init_params.pair_transition.relu,
                )
        elif transition_type == "swiglu":
            if use_cutedsl_pair_transition or use_fp8_pair_transition:
                self.pair_transition = SwiGLUTransitionV2(
                    c_in=c_z,
                    n=transition_n,
                    linear_init_params=linear_init_params.pair_transition.swiglu,
                    use_cutedsl_linear=use_cutedsl_pair_transition,
                    use_fp8_linear=use_fp8_pair_transition,
                )
            else:
                self.pair_transition = SwiGLUTransition(
                    c_in=c_z,
                    n=transition_n,
                    linear_init_params=linear_init_params.pair_transition.swiglu,
                )
        else:
            raise ValueError(f"Transition type {transition_type} is not available")

        self.ps_dropout_row_layer = DropoutRowwise(pair_dropout)

    def tri_mul_out_in_parallel(
        self,
        z: torch.Tensor,
        pair_mask: torch.Tensor,
        inplace_safe: bool,
        use_cueq_triangle_kernels: bool = False,
    ) -> torch.Tensor:
        """Parallel TMU: both outgoing and incoming read the same original z.

        This relaxes the sequential dependency between TMU_out and TMU_in.
        Instead of TMU_in reading z after TMU_out has modified it, both TMUs
        read the unmodified z and their residual updates are summed.
        At inference, both TMU calls can overlap on separate CUDA streams.
        """
        stream_out = torch.cuda.Stream()
        stream_in = torch.cuda.Stream()

        with torch.cuda.stream(stream_out):
            update_out = self.tri_mul_out(
                z,
                mask=pair_mask,
                inplace_safe=False,
                _add_with_inplace=False,
                use_cueq_triangle_kernels=use_cueq_triangle_kernels,
            )

        with torch.cuda.stream(stream_in):
            update_in = self.tri_mul_in(
                z,
                mask=pair_mask,
                inplace_safe=False,
                _add_with_inplace=False,
                use_cueq_triangle_kernels=use_cueq_triangle_kernels,
            )

        # Wait for both streams before combining
        torch.cuda.current_stream().wait_stream(stream_out)
        torch.cuda.current_stream().wait_stream(stream_in)

        if inplace_safe:
            z = z + self.ps_dropout_row_layer(update_out)
            z = z + self.ps_dropout_row_layer(update_in)
        else:
            z = z + self.ps_dropout_row_layer(update_out)
            z = z + self.ps_dropout_row_layer(update_in)

        return z

    def tri_mul_out_in(
        self,
        z: torch.Tensor,
        pair_mask: torch.Tensor,
        inplace_safe: bool,
        use_cueq_triangle_kernels: bool = False,
        use_triton_triangle_kernels: bool = False,  # absorbed — CuTe replaces this
    ) -> torch.Tensor:
        if self.use_parallel_tmu:
            return self.tri_mul_out_in_parallel(
                z=z,
                pair_mask=pair_mask,
                inplace_safe=inplace_safe,
                use_cueq_triangle_kernels=use_cueq_triangle_kernels,
            )

        if self.use_fast_triangle_multiplication:
            z = add(
                z,
                self.ps_dropout_row_layer(self.tri_mul_out(z, mask=pair_mask)),
                inplace=inplace_safe,
            )
            z = add(
                z,
                self.ps_dropout_row_layer(self.tri_mul_in(z, mask=pair_mask)),
                inplace=inplace_safe,
            )
            return z

        inplace_safe = inplace_safe and (not use_cueq_triangle_kernels)
        tmu_update = self.tri_mul_out(
            z,
            mask=pair_mask,
            inplace_safe=inplace_safe,
            _add_with_inplace=True,
            use_cueq_triangle_kernels=use_cueq_triangle_kernels,
        )
        if not inplace_safe:
            z = z + self.ps_dropout_row_layer(tmu_update)
        else:
            z = tmu_update

        del tmu_update

        tmu_update = self.tri_mul_in(
            z,
            mask=pair_mask,
            inplace_safe=inplace_safe,
            _add_with_inplace=True,
            use_cueq_triangle_kernels=use_cueq_triangle_kernels,
        )
        if not inplace_safe:
            z = z + self.ps_dropout_row_layer(tmu_update)
        else:
            z = tmu_update

        return z

    def tri_att_start_end(
        self,
        z: torch.Tensor,
        _attn_chunk_size: int | None,
        pair_mask: torch.Tensor,
        use_deepspeed_evo_attention: bool,
        use_cueq_triangle_kernels: bool,
        use_triton_triangle_kernels: bool = False,  # absorbed — FA4 replaces this
        use_lma: bool = False,
        inplace_safe: bool = False,
    ) -> torch.Tensor:
        z = add(
            z,
            self.ps_dropout_row_layer(
                self.tri_att_start(
                    z,
                    mask=pair_mask,
                    chunk_size=_attn_chunk_size,
                    use_deepspeed_evo_attention=use_deepspeed_evo_attention,
                    use_cueq_triangle_kernels=use_cueq_triangle_kernels,
                    use_lma=use_lma,
                    inplace_safe=inplace_safe,
                )
            ),
            inplace=inplace_safe,
        )

        z = z.transpose(-2, -3)
        if inplace_safe:
            z = z.contiguous()

        z = add(
            z,
            self.ps_dropout_row_layer(
                self.tri_att_end(
                    z,
                    mask=pair_mask.transpose(-1, -2),
                    chunk_size=_attn_chunk_size,
                    use_deepspeed_evo_attention=use_deepspeed_evo_attention,
                    use_cueq_triangle_kernels=use_cueq_triangle_kernels,
                    use_lma=use_lma,
                    inplace_safe=inplace_safe,
                )
            ),
            inplace=inplace_safe,
        )

        z = z.transpose(-2, -3)
        if inplace_safe:
            z = z.contiguous()

        return z

    def set_tmu_layer_indices(self, block_idx: int, total_blocks: int) -> None:
        """Set layer indices on both TMU modules for SAD-HODLR depth-gating.

        Called by patched PairFormerStack after all blocks are constructed.
        Each PairFormer block contains 2 TMUs: outgoing then incoming.
        """
        if hasattr(self, 'tri_mul_out') and hasattr(self.tri_mul_out, 'layer_idx'):
            self.tri_mul_out.layer_idx = block_idx * 2
            self.tri_mul_out.total_tmu_layers = total_blocks * 2
        if hasattr(self, 'tri_mul_in') and hasattr(self.tri_mul_in, 'layer_idx'):
            self.tri_mul_in.layer_idx = block_idx * 2 + 1
            self.tri_mul_in.total_tmu_layers = total_blocks * 2

    def forward(
        self,
        z: torch.Tensor,
        pair_mask: torch.Tensor,
        chunk_size: int | None = None,
        use_deepspeed_evo_attention: bool = False,
        use_cueq_triangle_kernels: bool = False,
        use_lma: bool = False,
        inplace_safe: bool = False,
        _mask_trans: bool = True,
        _attn_chunk_size: int | None = None,
    ) -> torch.Tensor:
        pair_trans_mask = pair_mask if _mask_trans else None

        if _attn_chunk_size is None:
            _attn_chunk_size = chunk_size

        # ── Persistent buffer mode ──────────────────────────────────────
        if self.use_persistent_buffer:
            from persistent_buffer import get_or_create_buffer
            buf = get_or_create_buffer(
                shape=tuple(z.shape), dtype=z.dtype, device=z.device,
            )
            buf.z = z  # copy input into persistent buffer
            z_view = buf.z

            # TMU pair
            z_view = self.tri_mul_out_in(
                z=z_view, pair_mask=pair_mask, inplace_safe=True,
                use_cueq_triangle_kernels=use_cueq_triangle_kernels,
            )
            # Attention pair
            z_view = self.tri_att_start_end(
                z=z_view, _attn_chunk_size=_attn_chunk_size, pair_mask=pair_mask,
                use_deepspeed_evo_attention=use_deepspeed_evo_attention,
                use_cueq_triangle_kernels=use_cueq_triangle_kernels,
                use_lma=use_lma, inplace_safe=True,
            )
            # Transition
            trans_out = self.pair_transition(
                z_view, mask=pair_trans_mask, chunk_size=chunk_size,
            )
            z_view = buf.add_update(z_view, trans_out)

            return z_view

        # ── Standard path ───────────────────────────────────────────────
        z = self.tri_mul_out_in(
            z=z,
            pair_mask=pair_mask,
            inplace_safe=inplace_safe,
            use_cueq_triangle_kernels=use_cueq_triangle_kernels,
        )

        z = self.tri_att_start_end(
            z=z,
            _attn_chunk_size=_attn_chunk_size,
            pair_mask=pair_mask,
            use_deepspeed_evo_attention=use_deepspeed_evo_attention,
            use_cueq_triangle_kernels=use_cueq_triangle_kernels,
            use_lma=use_lma,
            inplace_safe=inplace_safe,
        )

        z = add(
            z,
            self.pair_transition(
                z,
                mask=pair_trans_mask,
                chunk_size=chunk_size,
            ),
            inplace=inplace_safe,
        )

        return z


__all__ = ["PairformerBlockCute"]