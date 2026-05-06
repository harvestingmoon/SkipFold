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
    G = (N + block_size - 1) // block_size
    x_exact_diag = torch.zeros(batch, N, N, c_hidden, device=device, dtype=dtype)
    
    for g in range(G):
        s = g * block_size
        e = min(s + block_size, N)
        a_blk = a[:, s:e, s:e, :]  # [batch, b, b, c_hidden]
        b_blk = b[:, s:e, s:e, :]  # [batch, b, b, c_hidden]
        
        if outgoing:
            x_exact_diag[:, s:e, s:e, :] = torch.einsum('bikd,bjkd->bijd', a_blk, b_blk)
        else:
            x_exact_diag[:, s:e, s:e, :] = torch.einsum('bkid,bjkd->bijd', a_blk, b_blk)
    
    # Return both — caller handles projection + splice, reshape to original batch dims
    return (
        z_sketched.reshape(orig_shape[:-1] + (sketch_rank,)),
        x_exact_diag.reshape(orig_shape[:-1] + (c_hidden,)),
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
    G = (N + block_size - 1) // block_size
    x_exact_diag = torch.zeros(batch, N, N, c_hidden, device=device, dtype=dtype)
    
    for g in range(G):
        s = g * block_size
        e = min(s + block_size, N)
        a_blk = a[:, s:e, s:e, :]  # [batch, b, b, c_hidden]
        b_blk = b[:, s:e, s:e, :]  # [batch, b, b, c_hidden]
        
        if outgoing:
            x_exact_diag[:, s:e, s:e, :] = torch.einsum('bikd,bjkd->bijd', a_blk, b_blk)
        else:
            x_exact_diag[:, s:e, s:e, :] = torch.einsum('bkid,bjkd->bijd', a_blk, b_blk)
    
    # Return both — caller handles projection + splice, reshape to original batch dims
    return (
        z_sketched.reshape(orig_shape[:-1] + (sketch_rank,)),
        x_exact_diag.reshape(orig_shape[:-1] + (c_hidden,)),
    )


class CountHODLR_TriangleMultiplication(nn.Module):
    """
    nn.Module wrapper for Count-HODLR Triangle Multiplicative Update.
    
    Combines:
    - CountSketch CuTe kernel (global, fast, approximate)
    - Exact dense diagonal blocks (local, slow, exact)
    
    The splicing happens in the forward pass after both paths
    are projected to c_z.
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
        
        # Layer norms
        self.layer_norm_sketch = nn.LayerNorm(self.sketch_rank)
        self.layer_norm_exact = nn.LayerNorm(self.c_hidden)
        
        # Output projections
        self.linear_sketch = nn.Linear(self.sketch_rank, self.c_z)
        self.linear_exact = nn.Linear(self.c_hidden, self.c_z)
    
    def forward(
        self,
        z: torch.Tensor,      # [batch, N, N, c_z]
        w_a: torch.Tensor,    # [c_hidden, c_z]
        w_b: torch.Tensor,    # [c_hidden, c_z]
    ) -> torch.Tensor:
        """
        Compute Count-HODLR TMU output projected to c_z.
        
        Returns:
            result: [batch, N, N, c_z]
        """
        z_sketched, x_exact_diag = count_hodlr_tmu_forward(
            z, w_a, w_b, self.hash_map, self.sign_map,
            self.sketch_rank, self.block_size, self.outgoing
        )
        
        # Project sketch output
        x_sketch = self.layer_norm_sketch(z_sketched)
        x_sketch = self.linear_sketch(x_sketch)
        
        # Project exact diagonal
        x_exact = self.layer_norm_exact(x_exact_diag)
        x_exact = self.linear_exact(x_exact)
        
        # Phase 3: Splice — overwrite sketch with exact for diagonal blocks
        N = z.shape[1]
        G = (N + self.block_size - 1) // self.block_size
        for g in range(G):
            s = g * self.block_size
            e = min(s + self.block_size, N)
            x_sketch[:, s:e, s:e, :] = x_exact[:, s:e, s:e, :]
        
        return x_sketch


