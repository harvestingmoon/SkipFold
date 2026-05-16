"""
CountSketch + Count-HODLR Triangle Multiplicative Update.

All heavy operations use torch.bmm (cuBLAS backend).
No custom CuTe kernels required.

Architecture:
  Phase 1: Sketch weight matrices (tiny, one-time scatter_add)
  Phase 2: Project Z directly to sketch_rank (cuBLAS)
  Phase 3: bmm sketched outer product (cuBLAS)
  Phase 4: Exact dense diagonal blocks + splice (Count-HODLR only)
"""

import torch
import torch.nn as nn
from typing import Tuple

# CuTe DSL not needed for bmm-optimized path
_CUTE_DSL_AVAILABLE = False

def countsketch_tmu_cute_forward(
    z: torch.Tensor, w_a: torch.Tensor, w_b: torch.Tensor,
    hash_map: torch.Tensor, sign_map: torch.Tensor,
    sketch_rank: int, outgoing: bool = True,
) -> torch.Tensor:
    """CountSketch TMU -- torch.bmm path."""
    return countsketch_tmu_bmm_forward(
        z, w_a, w_b, hash_map, sign_map, sketch_rank, outgoing
    )


def countsketch_tmu_pytorch_implementation(
    z: torch.Tensor, w_a: torch.Tensor, w_b: torch.Tensor,
    hash_map: torch.Tensor, sign_map: torch.Tensor,
    sketch_rank: int, outgoing: bool = True,
) -> torch.Tensor:
    """Delegates to bmm-optimized path."""
    return countsketch_tmu_bmm_forward(
        z, w_a, w_b, hash_map, sign_map, sketch_rank, outgoing
    )


def countsketch_tmu_bmm_forward(
    z: torch.Tensor,              # [batch, N, N, c_z]
    w_a: torch.Tensor,            # [c_hidden, c_z]
    w_b: torch.Tensor,            # [c_hidden, c_z]
    hash_map: torch.Tensor,       # [c_hidden] int32
    sign_map: torch.Tensor,       # [c_hidden] float32
    sketch_rank: int,
    outgoing: bool = True,
) -> torch.Tensor:
    """
    BMM-optimized CountSketch TMU — all heavy ops are pure torch.bmm (cuBLAS).
    
    KEY INSIGHT: Sketch the tiny weight matrix FIRST, then project Z directly
    into sketch_rank space. This eliminates both the large intermediate tensor
    [batch,N,N,c_hidden] and the scatter_add_ bottleneck.
    
    Flow:
      1. W_sketched[r,d] = Σ_{k:hash[k]=r} sign[k]·W[k,d]    (tiny, one-time)
      2. a_sketch = Z @ W_A_sketched^T                        (cuBLAS contraction)
      3. result = bmm(a_sketch, b_sketch^T)                   (cuBLAS bmm)
    
    Same backend as the baseline's _combine_projections_bmm — the one that wins.
    """
    orig_shape = z.shape
    N, c_z = orig_shape[-2], orig_shape[-1]
    z = z.reshape(-1, N, N, c_z)
    batch = z.shape[0]
    c_hidden = w_a.shape[0]
    device = z.device
    dtype = z.dtype
    
    w_a = w_a.to(dtype)
    w_b = w_b.to(dtype)
    hash_map = hash_map.to(device)
    sign_map = sign_map.to(dtype).to(device)
    
    # === Stage 1: Sketch weight matrices (tiny: c_hidden×c_z → sketch_rank×c_z) ===
    W_A_sketched = torch.zeros(sketch_rank, c_z, device=device, dtype=dtype)
    W_A_signed = w_a * sign_map.unsqueeze(1)          # [c_hidden, c_z]
    W_A_sketched.scatter_add_(0, hash_map.unsqueeze(1).expand(-1, c_z), W_A_signed)
    
    W_B_sketched = torch.zeros(sketch_rank, c_z, device=device, dtype=dtype)
    W_B_signed = w_b * sign_map.unsqueeze(1)
    W_B_sketched.scatter_add_(0, hash_map.unsqueeze(1).expand(-1, c_z), W_B_signed)
    
    # === Stage 2: Project Z directly to sketch_rank (cuBLAS contraction, no large intermediate) ===
    a_sketch = torch.einsum('bijd,rd->bijr', z, W_A_sketched)   # [batch, N, N, sketch_rank]
    b_sketch = torch.einsum('bijd,rd->bijr', z, W_B_sketched)
    
    # === Stage 3: Sketched outer product (pure cuBLAS bmm — same as baseline!) ===
    if outgoing:
        a_bmm = a_sketch.permute(0, 3, 1, 2).reshape(batch * sketch_rank, N, N)
        b_bmm = b_sketch.permute(0, 3, 2, 1).reshape(batch * sketch_rank, N, N)
        result = torch.bmm(a_bmm, b_bmm)
        result = result.reshape(batch, sketch_rank, N, N).permute(0, 2, 3, 1).contiguous()
    else:
        a_bmm = a_sketch.permute(0, 3, 2, 1).reshape(batch * sketch_rank, N, N)
        b_bmm = b_sketch.permute(0, 3, 1, 2).reshape(batch * sketch_rank, N, N)
        result = torch.bmm(a_bmm, b_bmm)
        result = result.reshape(batch, sketch_rank, N, N).permute(0, 2, 3, 1).contiguous()
    
    return result.reshape(orig_shape[:-1] + (sketch_rank,))


# ============================================================================
# Legacy Alias for Backward Compatibility
# ============================================================================

def countsketch_tmu_pytorch_fallback(
    z: torch.Tensor,
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    hash_map: torch.Tensor,
    sign_map: torch.Tensor,
    sketch_rank: int,
    outgoing: bool = True,
) -> torch.Tensor:
    """
    Alias for countsketch_tmu_pytorch_implementation.
    Kept for backward compatibility with existing code.
    """
    return countsketch_tmu_pytorch_implementation(
        z, w_a, w_b, hash_map, sign_map, sketch_rank, outgoing
    )


# ============================================================================
# CountSketch channel primitives (sketch the GATED activations, not weights)
# ============================================================================

def countsketch_channel(
    x: torch.Tensor,              # [..., c_hidden]
    hash_map: torch.Tensor,       # [c_hidden] int32, values in [0, sketch_rank-1]
    sign_map: torch.Tensor,       # [c_hidden] float32, values in {-1, 1}
    sketch_rank: int,
) -> torch.Tensor:
    """
    CountSketch along the last (channel) dimension.
    
    result[..., r] = Σ_{i: hash[i]=r} sign[i] · x[..., i]
    
    This is an unbiased dimensionality reduction: c_hidden → sketch_rank.
    Used to compress gated activation vectors before the cubic bmm.
    """
    c_hidden = x.shape[-1]
    shape = [1] * (x.ndim - 1) + [c_hidden]
    hash_bc = hash_map.to(x.device).view(*shape).expand_as(x)
    sign_bc = sign_map.to(device=x.device, dtype=x.dtype).view(*shape)
    result = torch.zeros(*x.shape[:-1], sketch_rank, device=x.device, dtype=x.dtype)
    result.scatter_add_(-1, hash_bc, x * sign_bc)
    return result


def countsketch_unsketch(
    x_cs: torch.Tensor,           # [..., sketch_rank]
    hash_map: torch.Tensor,       # [c_hidden] int32
    sign_map: torch.Tensor,       # [c_hidden] float32 (NOT USED — see below)
    c_hidden: int,
) -> torch.Tensor:
    """
    Reverse CountSketch for bmm output: recover c_hidden-dim representation.
    
    Key insight: each sketch bucket stores sign[c]*a[c] and sign[c]*b[c].
    After bmm, the signal term is sign[c]²*a[c]⊗b[c] = a[c]⊗b[c] (correct!).
    So we just gather — NO sign multiplication needed (sign[c]² already = 1).
    
    result[..., i] = x_cs[..., hash[i]]
    
    This differs from standard CountSketch unsketch for single vectors, where
    sign[i]*cs(v)[hash[i]] recovers v[i] because cs(v)[hash[i]] = sign[i]*v[i].
    For the bmm product case, the sign squares to 1 during multiplication.
    """
    hash_idx = hash_map.to(x_cs.device)
    return x_cs[..., hash_idx]  # [..., c_hidden], no sign multiplication


# ============================================================================
# Nyström TMU — spatial index sampling (unbiased, no hash collisions)
# ============================================================================

def nystrom_tmu_forward(
    a: torch.Tensor,              # [batch, N, N, c_hidden] — GATED projection
    b: torch.Tensor,              # [batch, N, N, c_hidden] — GATED projection
    sampling_divisor: int = 3,    # M = ceil(N / divisor), adaptive to sequence length
    block_size: int = 128,
    outgoing: bool = True,
    rng_seed: int | None = None,
) -> Tuple[torch.Tensor, list]:
    """
    Nyström TMU — accelerates the cubic outer product by sampling spatial indices.
    
    Instead of summing over all N k-indices (O(N³)), sample M = ceil(N / divisor)
    indices and scale by N/M. M adapts to sequence length — longer sequences
    get more samples in absolute terms but the same sampling density.
    
    Math:
      Z_ij = sum_{k=1..N} A_ik * B_jk                        (exact)
      Ẑ_ij = (N/M) * sum_{k∈sample} A_ik * B_jk               (Nyström, unbiased)
      E[Ẑ] = Z,  Var ∝ (N-M)/M
    
    Per-layer independent resampling makes error zero-mean across blocks.
    Diagonal blocks are still exact (Phase 3).
    
    Args:
        a, b: GATED projections [batch, N, N, c_hidden]
        sampling_divisor: M = max(32, ceil(N / divisor)). Default 3 → M ≈ N/3.
        block_size: Diagonal block size for exact computation
        outgoing: Direction flag
        rng_seed: Optional seed for reproducible sampling
    
    Returns:
        x_nystrom: [batch, N, N, c_hidden] — Nyström-approximated bmm result
        diag_blocks: exact diagonal block tensors
    """
    orig_shape = a.shape
    *batch_dims, N, _, c_hidden = orig_shape
    a = a.reshape(-1, N, N, c_hidden)
    b = b.reshape(-1, N, N, c_hidden)
    batch, device, dtype = a.shape[0], a.device, a.dtype
    
    M = max(32, min(N, (N + sampling_divisor - 1) // sampling_divisor))
    scale = N / M  # unbiased estimator scaling
    
    # === Phase 1: Sample M spatial indices uniformly ===
    rng = torch.Generator(device=device).manual_seed(rng_seed) if rng_seed is not None else None
    sample = torch.randperm(N, generator=rng, device=device)[:M]  # [M]
    sample = sample.sort()[0]  # sort for coalesced memory access
    
    # === Phase 2: Nyström approximation of the outer product ===
    if outgoing:
        # k-dim is dim 2: sample along axis 2
        a_sub = a[:, :, sample, :]  # [batch, N, M, c_hidden]
        b_sub = b[:, :, sample, :]
        x_nystrom = torch.einsum('bikd,bjkd->bijd', a_sub, b_sub)
    else:
        # k-dim is dim 1: sample along axis 1
        a_sub = a[:, sample, :, :]  # [batch, M, N, c_hidden]
        b_sub = b[:, sample, :, :]
        x_nystrom = torch.einsum('bkid,bkjd->bijd', a_sub, b_sub)
    
    x_nystrom = x_nystrom * scale  # unbiased scaling
    
    # === Phase 3: Exact diagonal blocks (overwrite Nyström on diagonals) ===
    # IMPORTANT: x[i,j] = sum_{k=0}^{N-1} a[i,k]*b[j,k].  The k-axis must
    # span ALL N positions, not just the block [s,e).  Using a[:, s:e, s:e, :]
    # would silently restrict k to [s,e) — missing ~(N-B)/N of the sum.
    G = (N + block_size - 1) // block_size
    diag_blocks = []
    for g in range(G):
        s_idx = g * block_size
        e_idx = min(s_idx + block_size, N)
        if outgoing:
            # outgoing: x[i,j,d] = sum_k a[i,k,d]*b[j,k,d]  (k = dim 2)
            # rows i in [s,e], k over all N
            a_blk = a[:, s_idx:e_idx, :, :]  # [batch, B, N, c_hidden]
            b_blk = b[:, s_idx:e_idx, :, :]  # [batch, B, N, c_hidden]
            blk = torch.einsum('bikd,bjkd->bijd', a_blk, b_blk)  # [batch, B, B, c_hidden]
        else:
            # incoming: x[i,j,d] = sum_k a[k,i,d]*b[k,j,d]  (k = dim 1)
            # cols i in [s,e], k over all N
            a_blk = a[:, :, s_idx:e_idx, :]  # [batch, N, B, c_hidden]
            b_blk = b[:, :, s_idx:e_idx, :]  # [batch, N, B, c_hidden]
            blk = torch.einsum('bkid,bkjd->bijd', a_blk, b_blk)  # [batch, B, B, c_hidden]
        diag_blocks.append((s_idx, e_idx, blk))
    
    return (
        x_nystrom.reshape(*batch_dims, N, N, c_hidden),
        diag_blocks,
    )


# ============================================================================
# Count-HODLR TMU V2 — sketches GATED activations (correct)
# ============================================================================


def count_hodlr_tmu_forward_v2(
    a: torch.Tensor,              # [batch, N, N, c_hidden] — GATED projection
    b: torch.Tensor,              # [batch, N, N, c_hidden] — GATED projection
    hash_map: torch.Tensor,       # [c_hidden] int32
    sign_map: torch.Tensor,       # [c_hidden] float32
    sketch_rank: int,
    block_size: int = 128,
    outgoing: bool = True,
) -> Tuple[torch.Tensor, list]:
    """
    Count-HODLR TMU V2 — sketches the GATED activations (not the weights).
    
    Key fix over V1: the sigmoid gate σ(W_g·z) is applied BEFORE CountSketch,
    so the sketch captures the exact gated computation. The old V1 sketched
    raw projection weights and missed the gate entirely.
    
    Architecture:
      Phase 1: CountSketch a,b along channel dim → [N,N,r]  (scatter_add)
      Phase 2: Sketched bmm in r-dim space                     (cuBLAS, O(N³×r))
      Phase 3: Exact dense bmm on G diagonal blocks             (O(G×B³))
    
    The caller unsketches, applies checkpointed LN+Linear, and splices
    diagonal results BEFORE the output projection — so ALL entries
    use checkpoint weights (no random layers).
    
    Args:
        a, b: GATED projections [batch, N, N, c_hidden]
              (= σ(W_g·z_norm) ⊙ W_p·z_norm, already computed by caller)
        hash_map, sign_map: CountSketch tables [c_hidden]
        sketch_rank: Target sketch dimension (default 32)
        block_size: Diagonal block size (default 128)
        outgoing: Direction flag
    
    Returns:
        z_sketched: [batch, N, N, sketch_rank] — CountSketched bmm result
        diag_blocks: list of (start, end, block_tensor) tuples
                     where block_tensor is [batch, B, B, c_hidden] (exact bmm)
    """
    orig_shape = a.shape
    *batch_dims, N, _, c_hidden = orig_shape
    a = a.reshape(-1, N, N, c_hidden)
    b = b.reshape(-1, N, N, c_hidden)
    batch = a.shape[0]
    device = a.device
    dtype = a.dtype
    
    # === Phase 1: CountSketch gated activations along channel dim ===
    a_cs = countsketch_channel(a, hash_map, sign_map, sketch_rank)  # [batch, N, N, r]
    b_cs = countsketch_channel(b, hash_map, sign_map, sketch_rank)  # [batch, N, N, r]
    
    # === Phase 2: Sketched bmm (O(N³ × r) instead of O(N³ × c_hidden)) ===
    if outgoing:
        a_bmm = a_cs.permute(0, 3, 1, 2).reshape(batch * sketch_rank, N, N)
        b_bmm = b_cs.permute(0, 3, 2, 1).reshape(batch * sketch_rank, N, N)
    else:
        a_bmm = a_cs.permute(0, 3, 2, 1).reshape(batch * sketch_rank, N, N)
        b_bmm = b_cs.permute(0, 3, 1, 2).reshape(batch * sketch_rank, N, N)
    z_sketched = torch.bmm(a_bmm, b_bmm)
    z_sketched = z_sketched.reshape(batch, sketch_rank, N, N).permute(0, 2, 3, 1).contiguous()
    
    # === Phase 3: Exact diagonal blocks (exact bmm on gated a,b) ===
    # IMPORTANT: x[i,j] = sum_{k=0}^{N-1} a[i,k]*b[j,k].  k must span ALL N,
    # not just the block [s,e).  The square slice a[:, s:e, s:e, :] was wrong.
    G = (N + block_size - 1) // block_size
    diag_blocks = []
    for g in range(G):
        s = g * block_size
        e = min(s + block_size, N)
        if outgoing:
            # outgoing: k is dim 2; rows i in [s,e], k over all N
            a_blk = a[:, s:e, :, :]  # [batch, B, N, c_hidden]
            b_blk = b[:, s:e, :, :]  # [batch, B, N, c_hidden]
            blk = torch.einsum('bikd,bjkd->bijd', a_blk, b_blk)  # [batch, B, B, c_hidden]
        else:
            # incoming: k is dim 1; cols i in [s,e], k over all N
            a_blk = a[:, :, s:e, :]  # [batch, N, B, c_hidden]
            b_blk = b[:, :, s:e, :]  # [batch, N, B, c_hidden]
            blk = torch.einsum('bkid,bkjd->bijd', a_blk, b_blk)  # [batch, B, B, c_hidden]
        diag_blocks.append((s, e, blk))  # blk: [batch, B, B, c_hidden]
    
    return (
        z_sketched.reshape(*batch_dims, N, N, sketch_rank),
        diag_blocks,
    )


# ============================================================================
# Legacy: old count_hodlr_tmu_forward (kept for backward compat, use V2!)
# ============================================================================


def count_hodlr_tmu_forward(
    z: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
    w_a: torch.Tensor, w_b: torch.Tensor,
    hash_map: torch.Tensor, sign_map: torch.Tensor,
    sketch_rank: int, block_size: int = 128, outgoing: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Legacy wrapper — delegates to V2, ignoring z, w_a, w_b."""
    return count_hodlr_tmu_forward_v2(
        a, b, hash_map, sign_map, sketch_rank, block_size, outgoing
    )




def countsketch_tmu_pytorch_fallback(
    z: torch.Tensor,
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    hash_map: torch.Tensor,
    sign_map: torch.Tensor,
    sketch_rank: int,
    outgoing: bool = True,
) -> torch.Tensor:
    """
    Alias for countsketch_tmu_pytorch_implementation.
    Kept for backward compatibility with existing code.
    """
    return countsketch_tmu_pytorch_implementation(
        z, w_a, w_b, hash_map, sign_map, sketch_rank, outgoing
    )


# ============================================================================
# Count-HODLR TMU (CuTe DSL CountSketch + exact dense diagonal splice)
# ============================================================================

def count_hodlr_tmu_forward(
    z: torch.Tensor,              # [batch, N, N, c_z] (for CuTe sketch path)
    a: torch.Tensor,              # [batch, N, N, c_hidden] (pre-projected, for exact diag)
    b: torch.Tensor,              # [batch, N, N, c_hidden] (pre-projected, for exact diag)
    w_a: torch.Tensor,            # [c_hidden, c_z]
    w_b: torch.Tensor,            # [c_hidden, c_z]
    hash_map: torch.Tensor,       # [c_hidden] int32
    sign_map: torch.Tensor,       # [c_hidden] float32
    sketch_rank: int,
    block_size: int = 128,
    outgoing: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Count-HODLR Triangle Multiplicative Update forward pass.
    
    Architecture:
      Phase 1: Global CountSketch for all N×N interactions → O(N² × r)
      Phase 2: Exact dense bmm for G diagonal blocks → O(G × B³)
      Phase 3: Splice exact diagonals into sketch output
    
    The CuTe CountSketch kernel handles Phase 1 (the heavy part).
    Phases 2-3 are done in PyTorch (trivially small: ~0.1ms at N=512).
    
    Args:
        z: Input pair representation [batch, N, N, c_z]
        w_a, w_b: Projection weights [c_hidden, c_z]
        hash_map, sign_map: CountSketch hash/sign tables [c_hidden]
        sketch_rank: Target sketch dimension
        block_size: Diagonal block size for exact dense computation
        outgoing: Direction flag
    
    Returns:
        CountSketch output: [batch, N, N, sketch_rank]
        (The caller handles projection from sketch_rank → c_z and
         exact-diagonal projection + splice)
    
    This function returns the CountSketch output AND the exact diagonal
    result bundled together. The caller splices them.
    """
    orig_shape = z.shape
    N, c_z = orig_shape[-2], orig_shape[-1]
    z = z.reshape(-1, N, N, c_z)
    a = a.reshape(-1, N, N, a.shape[-1])
    b = b.reshape(-1, N, N, b.shape[-1])
    batch = z.shape[0]
    c_hidden = a.shape[-1]
    device = z.device
    dtype = z.dtype
    
    # === Phase 1: Global CountSketch (CuTe kernel or PyTorch fallback) ===
    z_sketched = countsketch_tmu_cute_forward(
        z, w_a, w_b, hash_map, sign_map, sketch_rank, outgoing
    )  # [batch, N, N, sketch_rank]
    
    # === Phase 2: Exact diagonal blocks (use pre-projected a, b) ===
    # Do NOT allocate full N×N×c_hidden. Instead return per-block tensors.
    # At N=6144 the dense allocation would be ~9.6 GB vs ~200 MB for blocks.
    G = (N + block_size - 1) // block_size
    diag_blocks = []
    
    for g in range(G):
        s = g * block_size
        e = min(s + block_size, N)
        a_blk = a[:, s:e, s:e, :]  # [batch, b, b, c_hidden]
        b_blk = b[:, s:e, s:e, :]  # [batch, b, b, c_hidden]
        
        if outgoing:
            blk = torch.einsum('bikd,bjkd->bijd', a_blk, b_blk)
        else:
            blk = torch.einsum('bkid,bjkd->bijd', a_blk, b_blk)
        diag_blocks.append((s, e, blk))
    
    return (
        z_sketched.reshape(orig_shape[:-1] + (sketch_rank,)),
        diag_blocks,
    )


class CountHODLR_TriangleMultiplication(nn.Module):
    """
    nn.Module wrapper for Count-HODLR Triangle Multiplicative Update (V2).
    Uses V2 path: sketches gated activations, unsketches before output projection.
    """
    
    def __init__(
        self,
        c_z: int,
        c_hidden: int,
        sketch_rank: int = 128,
        block_size: int = 128,
        sketch_seed: int = 42,
        outgoing: bool = True,
    ):
        super().__init__()
        self.c_z = c_z
        self.c_hidden = c_hidden
        self.sketch_rank = sketch_rank
        self.block_size = block_size
        self.outgoing = outgoing
        
        # CountSketch hash/sign tables
        rng = torch.Generator().manual_seed(sketch_seed)
        hash_map = torch.randint(0, self.sketch_rank, (self.c_hidden,), generator=rng, dtype=torch.int32)
        sign_map = (torch.randint(0, 2, (self.c_hidden,), generator=rng).float() * 2.0 - 1.0)
        self.register_buffer('hash_map', hash_map)
        self.register_buffer('sign_map', sign_map)
        
        # Output projection uses checkpoint-compatible c_hidden → c_z
        self.layer_norm_out = nn.LayerNorm(self.c_hidden)
        self.linear_out = nn.Linear(self.c_hidden, self.c_z)
    
    def forward(
        self,
        a: torch.Tensor,      # [batch, N, N, c_hidden] — GATED
        b: torch.Tensor,      # [batch, N, N, c_hidden] — GATED
    ) -> torch.Tensor:
        """Compute Count-HODLR TMU output projected to c_z."""
        z_sketched, diag_blocks = count_hodlr_tmu_forward_v2(
            a, b, self.hash_map, self.sign_map,
            self.sketch_rank, self.block_size, self.outgoing
        )
        
        # Unsketch → c_hidden space (unbiased estimate of exact bmm result)
        x = countsketch_unsketch(z_sketched, self.hash_map, self.sign_map, self.c_hidden)
        
        # Splice exact diagonal blocks BEFORE LayerNorm (common output path)
        for s, e, blk in diag_blocks:
            x[..., s:e, s:e, :] = blk
        
        # Output projection with checkpoint weights
        x = self.layer_norm_out(x)
        x = self.linear_out(x)
        return x


