"""Persistent Pair Buffer: pre-allocated GPU memory pool for PairFormer.

Eliminates per-operation cudaMalloc/cudaFree by pre-allocating buffers
for the pair tensor z and all intermediate updates. Uses in-place tensor
operations and an optional CuTeDSL fused dropout-add kernel.

Usage:
    buf = PersistentPairBuffer(shape, dtype, device)
    z_view = buf.z           # pre-allocated pair tensor
    update = buf.get_update()  # pre-allocated update buffer
    buf.add_update(z_view, update)  # in-place: z += dropout(update)
"""

from __future__ import annotations

import torch

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack
    _CUTE_AVAILABLE = True
except ImportError:
    cutlass = None
    cute = None
    from_dlpack = None
    _CUTE_AVAILABLE = False


class PersistentPairBuffer:
    """Pre-allocated memory pool for a single PairFormer block's tensors.

    At inference, the pair tensor z and its updates have fixed shapes.
    This pool pre-allocates all buffers once and reuses them across
    blocks and recycling iterations, eliminating GPU allocator overhead.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        use_cute_fused_add: bool = True,
    ):
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.use_cute_fused_add = use_cute_fused_add and _CUTE_AVAILABLE

        # Primary buffers
        self._z = torch.empty(shape, dtype=dtype, device=device)
        self._update = torch.empty(shape, dtype=dtype, device=device)
        self._scratch = torch.empty(shape, dtype=dtype, device=device)

        # Statistics
        self.alloc_count = 0
        self.add_count = 0

    @property
    def z(self) -> torch.Tensor:
        """View of the pre-allocated pair tensor."""
        return self._z

    @z.setter
    def z(self, tensor: torch.Tensor) -> None:
        """Copy external tensor into the pre-allocated buffer."""
        self._z.copy_(tensor)

    def get_update(self) -> torch.Tensor:
        """Get pre-allocated update buffer (contents undefined)."""
        self.alloc_count += 1
        return self._update

    def get_scratch(self) -> torch.Tensor:
        """Get pre-allocated scratch buffer."""
        return self._scratch

    def add_update(
        self,
        z: torch.Tensor,
        update: torch.Tensor,
        dropout_fn=None,
    ) -> torch.Tensor:
        """In-place: z += dropout(update). Returns z (same underlying buffer).

        Uses a fused CuTeDSL kernel when available, otherwise PyTorch's add_.
        At inference, dropout is identity so this reduces to a simple axpy.
        """
        self.add_count += 1

        if dropout_fn is not None and not isinstance(dropout_fn, torch.nn.Identity):
            # Apply dropout first (only during training)
            dropout_fn(update)

        if self.use_cute_fused_add:
            _fused_add_inplace_cute(z, update)
        else:
            z.add_(update)

        return z

    def reset_stats(self) -> None:
        self.alloc_count = 0
        self.add_count = 0


# ── Global buffer registry ─────────────────────────────────────────────────
_BUFFER_REGISTRY: dict[int, PersistentPairBuffer] = {}


def get_or_create_buffer(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    use_cute: bool = True,
) -> PersistentPairBuffer:
    """Get or create a persistent buffer for the given shape."""
    key = (shape, dtype, str(device))
    key_hash = hash(key)
    if key_hash not in _BUFFER_REGISTRY:
        _BUFFER_REGISTRY[key_hash] = PersistentPairBuffer(
            shape=shape, dtype=dtype, device=device, use_cute_fused_add=use_cute,
        )
    return _BUFFER_REGISTRY[key_hash]


def clear_buffer_registry() -> None:
    _BUFFER_REGISTRY.clear()


# ── CuTeDSL fused in-place add kernel ──────────────────────────────────────
_FUSED_ADD_COMPILED = {}

if _CUTE_AVAILABLE:

    @cute.kernel
    def _fused_add_kernel(
        g_z: cute.Tensor,
        g_update: cute.Tensor,
    ):
        """Elementwise in-place add: z[i] += update[i].

        Simple fused kernel that avoids a separate PyTorch kernel launch.
        Each thread processes a vector of elements for coalesced access.
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        # Total elements
        nelem = cutlass.const_expr(cute.size(g_z))
        threads = cutlass.const_expr(cute.arch.BLOCK_SIZE)

        # Each thread processes multiple elements (grid-stride loop)
        for idx in cutlass.range(tidx + bidx * threads, nelem, threads * cute.arch.GRID_SIZE):
            g_z[idx] = g_z[idx] + g_update[idx]

    _fused_add_kernel.__vec_size__ = 4  # vectorized bf16 access


def _fused_add_inplace_cute(z: torch.Tensor, update: torch.Tensor) -> None:
    """In-place add using CuTeDSL kernel: z += update."""
    if not _CUTE_AVAILABLE:
        z.add_(update)
        return

    key = (z.shape, z.dtype, z.device)
    if key not in _FUSED_ADD_COMPILED:
        g_z = from_dlpack(z.detach())
        g_u = from_dlpack(update.detach())
        # Compile kernel
        _fused_add_kernel(g_z, g_u)
        _FUSED_ADD_COMPILED[key] = True

    g_z = from_dlpack(z)
    g_u = from_dlpack(update)
    _fused_add_kernel(g_z, g_u)
