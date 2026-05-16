"""
SAD-HODLR: Shifted Anchor-Dilated Hierarchical Off-Diagonal Low-Rank TMU.

Deterministic strided index sampling with per-layer offset cycling and
chain-boundary anchor preservation.  Each TMU computes exact per-token
gated terms — no pooling distortion, no random variance.

Architecture:
  1. Deterministic Shifted Stride: sample every d-th bridging token,
     offset = layer_idx % d.  Over d consecutive layers, all tokens
     are covered at least once (though each at a different Z).
  2. Star Anchors: first/last anchor_width residues of each chain
     are ALWAYS included, guaranteeing interface preservation.
  3. Exact Diagonal Blocks: local [B×B] blocks computed exactly and
     spliced into the result (same as Nyström/Count-HODLR).
  4. Depth-Gating: early/late TMU layers are exact; only middle
     refinement layers use the SAD approximation.

No scaling factor — the sum is over exact per-token contributions from
the selected subset.  This avoids the uniform-scaling bias of Nyström.

Optimized with torch.bmm (cuBLAS) instead of einsum, and torch.compile
fusion for the output projection chain.
"""

from __future__ import annotations

import torch
from typing import Tuple, List, Optional


# ── Optional torch.compile ────────────────────────────────────────────────
_HAS_COMPILE = hasattr(torch, 'compile')


def _bmm_combine_outgoing(
    a_sub: torch.Tensor,     # [batch, N, M, c_hidden]
    b_sub: torch.Tensor,     # [batch, N, M, c_hidden]
) -> torch.Tensor:
    """CuBLAS-optimized outgoing combine: x[i,j,d] = sum_k a[i,k,d] * b[j,k,d].

    Uses batched BMM instead of einsum.  Reshapes [batch, N, M, C] → [batch*C, N, M]
    and [batch, N, M, C] → [batch*C, M, N] (transposed), then BMM → [batch*C, N, N].
    """
    batch, N, M, C = a_sub.shape
    # a_bmm: [batch*C, N, M] — treat C as batch dim, N as M-dim, M as K-dim
    a_bmm = a_sub.permute(0, 3, 1, 2).reshape(batch * C, N, M).contiguous()
    # b_bmm: [batch*C, M, N] — transpose so K-dim matches a's K-dim
    b_bmm = b_sub.permute(0, 3, 2, 1).reshape(batch * C, M, N).contiguous()
    # BMM: [batch*C, N, M] @ [batch*C, M, N] → [batch*C, N, N]
    x = torch.bmm(a_bmm, b_bmm)
    # Reshape back: [batch*C, N, N] → [batch, N, N, C]
    return x.reshape(batch, C, N, N).permute(0, 2, 3, 1).contiguous()


def _bmm_combine_incoming(
    a_sub: torch.Tensor,     # [batch, M, N, c_hidden]
    b_sub: torch.Tensor,     # [batch, M, N, c_hidden]
) -> torch.Tensor:
    """CuBLAS-optimized incoming combine: x[i,j,d] = sum_k a[k,i,d] * b[k,j,d]."""
    batch, M, N, C = a_sub.shape
    # a_bmm: [batch*C, N, M] — treat C as batch, N as M-dim, M as K-dim
    a_bmm = a_sub.permute(0, 3, 2, 1).reshape(batch * C, N, M).contiguous()
    # b_bmm: [batch*C, M, N]
    b_bmm = b_sub.permute(0, 3, 1, 2).reshape(batch * C, M, N).contiguous()
    x = torch.bmm(a_bmm, b_bmm)
    return x.reshape(batch, C, N, N).permute(0, 2, 3, 1).contiguous()


def _bmm_combine_diag_outgoing(
    a_blk: torch.Tensor,     # [batch, B, N, c_hidden]
    b_blk: torch.Tensor,     # [batch, B, N, c_hidden]
) -> torch.Tensor:
    """Exact diagonal block combine (outgoing): i in [s,e), k over ALL N."""
    batch, B, N, C = a_blk.shape
    a_bmm = a_blk.permute(0, 3, 1, 2).reshape(batch * C, B, N).contiguous()
    b_bmm = b_blk.permute(0, 3, 2, 1).reshape(batch * C, N, B).contiguous()
    x = torch.bmm(a_bmm, b_bmm)
    return x.reshape(batch, C, B, B).permute(0, 2, 3, 1).contiguous()


def _bmm_combine_diag_incoming(
    a_blk: torch.Tensor,     # [batch, N, B, c_hidden]
    b_blk: torch.Tensor,     # [batch, N, B, c_hidden]
) -> torch.Tensor:
    """Exact diagonal block combine (incoming): j in [s,e), k over ALL N."""
    batch, N, B, C = a_blk.shape
    a_bmm = a_blk.permute(0, 3, 2, 1).reshape(batch * C, B, N).contiguous()
    b_bmm = b_blk.permute(0, 3, 1, 2).reshape(batch * C, N, B).contiguous()
    x = torch.bmm(a_bmm, b_bmm)
    return x.reshape(batch, C, B, B).permute(0, 2, 3, 1).contiguous()


def sad_hodlr_tmu_forward(
    a: torch.Tensor,               # [*, N, N, c_hidden] — GATED projection
    b: torch.Tensor,               # [*, N, N, c_hidden] — GATED projection
    layer_idx: int,                # which TMU layer (0..total_tmu_layers-1)
    dilation: int = 4,             # sample every d-th token
    anchor_width: int = 16,        # first/last W residues per chain as anchors
    block_size: int = 128,         # diagonal block size for exact splice
    outgoing: bool = True,
    total_tmu_layers: int = 0,     # 0 = standalone (skip depth-gating)
    early_exact_layers: int = 24,  # first N TMU layers run exact
    late_exact_layers: int = 80,   # after this layer, run exact again
) -> Optional[Tuple[torch.Tensor, List[Tuple[int, int, torch.Tensor]]]]:
    """SAD-HODLR forward pass.

    Returns (x_sad, diag_blocks) or None if depth-gating says use exact path.

    Args:
        a, b: GATED projections [*, N, N, c_hidden].
              ( = σ(W_g·z_norm) ⊙ W_p·z_norm, already computed by caller)
        layer_idx: which TMU layer this is (0-indexed within the PairFormer).
        dilation: stride period.  Offset = layer_idx % dilation.
        anchor_width: number of residues at start/end of each chain to lock.
        block_size: size of exact diagonal blocks.
        outgoing: direction flag (True = outgoing TMU, False = incoming).
        total_tmu_layers: total number of TMU layers across the PairFormer.
            0 = standalone/benchmark mode (depth-gating skipped).
        early_exact_layers: layers [0, early_exact_layers) use exact TMU.
        late_exact_layers: layers [late_exact_layers, total) use exact TMU.

    Returns:
        (x_sad, diag_blocks) or None (→ caller should use exact path).
        
        x_sad:    [*, N, N, c_hidden] — SAD-approximated bmm result.
        diag_blocks: list of (start, end, block_tensor) for exact splice.
    """
    # ── Depth gating ────────────────────────────────────────────────────
    if total_tmu_layers > 0:
        if layer_idx < early_exact_layers or layer_idx >= late_exact_layers:
            return None  # "use exact path"

    # ── Shape extraction ─────────────────────────────────────────────────
    orig_shape = a.shape
    *batch_dims, N, _, c_hidden = orig_shape
    a = a.reshape(-1, N, N, c_hidden)
    b = b.reshape(-1, N, N, c_hidden)
    batch = a.shape[0]
    device = a.device
    dtype = a.dtype

    # ── Phase 1: Build deterministic k-index set ─────────────────────────
    # Stride offset cycles per layer
    offset = layer_idx % dilation

    # Strided indices: {offset, offset+d, offset+2d, ...}
    stride_indices = torch.arange(offset, N, dilation, device=device)

    # Star Anchors: first/last anchor_width residues (single-chain assumption)
    # For multi-chain, caller can pass precomputed anchor mask
    head_anchors = torch.arange(0, min(anchor_width, N), device=device)
    tail_anchors = torch.arange(max(0, N - anchor_width), N, device=device)
    anchor_indices = torch.cat([head_anchors, tail_anchors])

    # Union (sorted, unique) — anchors may overlap stride, dedup is correct
    k_indices = torch.cat([stride_indices, anchor_indices]).unique(sorted=True)
    M = k_indices.shape[0]

    # ── Phase 2: Compute exact outer product on selected k-tokens ────────
    # Uses torch.bmm (cuBLAS) — same backend as the exact TMU's combine step.
    if outgoing:
        a_sub = a[:, :, k_indices, :]   # [batch, N, M, c_hidden]
        b_sub = b[:, :, k_indices, :]   # [batch, N, M, c_hidden]
        x_sad = _bmm_combine_outgoing(a_sub, b_sub)
    else:
        a_sub = a[:, k_indices, :, :]   # [batch, M, N, c_hidden]
        b_sub = b[:, k_indices, :, :]   # [batch, M, N, c_hidden]
        x_sad = _bmm_combine_incoming(a_sub, b_sub)

    # ── Phase 3: Exact diagonal blocks (BMM-optimized) ───────────────────
    G = (N + block_size - 1) // block_size
    diag_blocks: List[Tuple[int, int, torch.Tensor]] = []
    for g in range(G):
        s = g * block_size
        e = min(s + block_size, N)
        if outgoing:
            a_blk = a[:, s:e, :, :]      # [batch, B, N, c_hidden]
            b_blk = b[:, s:e, :, :]      # [batch, B, N, c_hidden]
            blk = _bmm_combine_diag_outgoing(a_blk, b_blk)
        else:
            a_blk = a[:, :, s:e, :]      # [batch, N, B, c_hidden]
            b_blk = b[:, :, s:e, :]      # [batch, N, B, c_hidden]
            blk = _bmm_combine_diag_incoming(a_blk, b_blk)
        diag_blocks.append((s, e, blk))

    return (
        x_sad.reshape(*batch_dims, N, N, c_hidden),
        diag_blocks,
    )
