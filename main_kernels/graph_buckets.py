"""
CUDA Graph Bucketing for Pairformer inference.

Pre-captures CUDA Graphs for a small set of fixed sequence-length buckets
so per-protein graph recapture is never needed.  Tensors are zero-padded
to the next-up bucket size, masks are rebuilt on the padded shape, and
replayed graphs are numerically identical to eager execution.

Usage (benchmark / test harness)::

    from graph_buckets import GraphBucketManager, pad_to_bucket

    mgr = GraphBucketManager(buckets=[512, 1024, 2048, 4096])
    mgr.warmup(fn=my_pairformer_block, example_inputs=(z0, pair_mask0), ...)
    # ... per protein:
    bucket_N = mgr.route(len(seq))
    z_padded, mask_padded = pad_to_bucket(z, token_mask, bucket_N)
    output = mgr.replay(bucket_N, z_padded, mask_padded)

Integration (runner)::

    mgr = GraphBucketManager.from_sequence_histogram(lengths, num_buckets=5)
    mgr.capture_for_module(my_pairformer_stack, example_batch)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


# ══════════════════════════════════════════════════════════════════════════════
# Padding helpers
# ══════════════════════════════════════════════════════════════════════════════

def pad_to_bucket(
    z: torch.Tensor,
    token_mask: torch.Tensor,
    bucket_N: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad pair representation and rebuild masks to ``bucket_N``.

    Args:
        z: [*, N, N, C_z] pair representation.
        token_mask: [*, N] token mask (1 = real, 0 = pad).
        bucket_N: Target padded sequence length (must be ≥ N).

    Returns:
        (z_padded, pair_mask_padded) where:
        - z_padded: [*, bucket_N, bucket_N, C_z], zero beyond original N.
        - pair_mask_padded: [*, bucket_N, bucket_N], 1 for real×real, 0 elsewhere.
    """
    N = z.shape[-2]
    if bucket_N < N:
        raise ValueError(f"bucket_N ({bucket_N}) must be ≥ sequence length ({N})")
    if bucket_N == N:
        # No padding needed — rebuild mask for consistency.
        pair_mask = token_mask[..., None] * token_mask[..., None, :]
        return z, pair_mask

    # Pad pair representation: zero-fill beyond N along both spatial dims.
    pad_dims = [0, 0, 0, bucket_N - N, 0, bucket_N - N]  # (left, right) per dim, last dim first
    z_padded = torch.nn.functional.pad(z, pad_dims, mode="constant", value=0.0)

    # Pad token mask and rebuild pair mask.
    token_mask_padded = torch.nn.functional.pad(
        token_mask, [0, bucket_N - N], mode="constant", value=0.0
    )
    pair_mask_padded = token_mask_padded[..., None] * token_mask_padded[..., None, :]

    return z_padded, pair_mask_padded


def pad_single_to_bucket(
    s: torch.Tensor,
    token_mask: torch.Tensor,
    bucket_N: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad single representation and token mask to ``bucket_N``.

    Args:
        s: [*, N, C_s] single representation.
        token_mask: [*, N] token mask.
        bucket_N: Target padded sequence length.

    Returns:
        (s_padded, token_mask_padded).
    """
    N = s.shape[-2]
    if bucket_N < N:
        raise ValueError(f"bucket_N ({bucket_N}) must be ≥ sequence length ({N})")
    if bucket_N == N:
        return s, token_mask

    s_padded = torch.nn.functional.pad(s, [0, 0, 0, bucket_N - N], mode="constant", value=0.0)
    token_mask_padded = torch.nn.functional.pad(
        token_mask, [0, bucket_N - N], mode="constant", value=0.0
    )
    return s_padded, token_mask_padded


# ══════════════════════════════════════════════════════════════════════════════
# Graph cache entry
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class _GraphEntry:
    """One captured CUDA Graph for a specific bucket + module signature."""
    bucket_N: int
    graph: torch.cuda.CUDAGraph
    static_inputs: List[torch.Tensor]   # buffers that .copy_() before replay
    output_refs: List[torch.Tensor]     # output tensors populated by replay


# ══════════════════════════════════════════════════════════════════════════════
# Bucket manager
# ══════════════════════════════════════════════════════════════════════════════

class GraphBucketManager:
    """Manages pre-captured CUDA Graphs for a fixed set of sequence-length buckets.

    Typical workflow:
        1. Construct with desired bucket sizes.
        2. Call ``capture_for_pairformer_block(...)`` once per bucket.
        3. At inference time, call ``route(N)`` → bucket_N, then pad inputs,
           then ``replay(bucket_N, ...)``.

    Bucket selection uses smallest bucket ≥ N (or the largest bucket if N
    exceeds all buckets).
    """

    def __init__(self, buckets: Sequence[int]):
        if not buckets:
            raise ValueError("At least one bucket size is required.")
        self.buckets = sorted(buckets)
        self._entries: Dict[int, _GraphEntry] = {}

    # ── routing ──────────────────────────────────────────────────────────────

    def route(self, seq_len: int) -> int:
        """Return the bucket size to use for a given sequence length."""
        for b in self.buckets:
            if b >= seq_len:
                return b
        return self.buckets[-1]  # fallback: largest bucket

    def padding_waste(self, seq_len: int) -> int:
        """Return number of padded positions for a given sequence length."""
        return self.route(seq_len) - seq_len

    # ── graph capture ────────────────────────────────────────────────────────

    def capture_for_module(
        self,
        bucket_N: int,
        forward_fn: Callable[..., Any],
        example_kwargs: Dict[str, torch.Tensor],
        warmup_iters: int = 3,
        output_is_tuple: bool = True,
    ) -> None:
        """Capture a CUDA Graph for one bucket.

        Args:
            bucket_N: The bucket size to capture.
            forward_fn: A callable that takes keyword arguments matching
                        ``example_kwargs`` and returns tensors.
            example_kwargs: Example inputs at the bucket size.  The captured
                            graph will use static clones of these tensors.
            warmup_iters: Number of warm-up iterations before capture.
            output_is_tuple: Whether the function returns a tuple of tensors.
        """
        if bucket_N in self._entries:
            return  # already captured

        # Clone example inputs as static buffers.
        static_kwargs = {}
        static_inputs: List[torch.Tensor] = []
        for key, tensor in example_kwargs.items():
            clone = tensor.clone()
            static_kwargs[key] = clone
            static_inputs.append(clone)

        # Build a closure that re-assigns the static tensors each time.
        def _forward():
            return forward_fn(**static_kwargs)

        with torch.no_grad():
            # Warm-up.
            for _ in range(max(1, warmup_iters)):
                _ = _forward()
            torch.cuda.synchronize()

            # Capture.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = _forward()
            torch.cuda.synchronize()

        # Keep references to outputs so they are materialised.
        if output_is_tuple and isinstance(outputs, tuple):
            output_refs = list(outputs)
        elif isinstance(outputs, torch.Tensor):
            output_refs = [outputs]
        else:
            output_refs = [outputs]

        self._entries[bucket_N] = _GraphEntry(
            bucket_N=bucket_N,
            graph=graph,
            static_inputs=static_inputs,
            output_refs=output_refs,
        )

    def capture_for_pairformer_block(
        self,
        bucket_N: int,
        block: nn.Module,
        c_z: int,
        batch_size: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        warmup_iters: int = 3,
    ) -> None:
        """Convenience: capture a graph for a PairformerBlock-like module.

        Constructs example inputs of shape [batch, bucket_N, bucket_N, c_z]
        with an all-ones pair mask, then calls ``capture_for_module``.
        """
        device = next(block.parameters()).device
        z = torch.randn(batch_size, bucket_N, bucket_N, c_z,
                        device=device, dtype=dtype)
        pair_mask = torch.ones(batch_size, bucket_N, bucket_N,
                               device=device, dtype=dtype)

        def _forward(z, pair_mask):
            return block.forward(z=z, pair_mask=pair_mask)

        self.capture_for_module(
            bucket_N=bucket_N,
            forward_fn=_forward,
            example_kwargs={"z": z, "pair_mask": pair_mask},
            warmup_iters=warmup_iters,
            output_is_tuple=False,
        )

    def capture_for_pairformer_superblock(
        self,
        bucket_N,
        blocks: List[nn.Module],
        c_s: int,
        c_z: int,
        leading_shape: Tuple[int, ...] = (1,),
        dtype: torch.dtype = torch.bfloat16,
        warmup_iters: int = 3,
        inplace_safe: bool = False,
        _mask_trans: bool = True,
    ) -> None:
        """Capture K consecutive PairFormerBlocks as one CUDA Graph.

        Unlike ``capture_for_pairformer_block`` which captures only the inner
        pair stack (``PairBlock``), this method captures the **full**
        ``PairFormerBlock.forward`` including the single-stream attention and
        transition operations.  Multiple blocks are composed into a single
        graph, reducing the number of private CUDA memory pools from 48
        (one per block) to 48 / K (one per superblock).

        Args:
            bucket_N:
                Padded sequence length for the bucket.  Also used as the
                dictionary key in ``self._entries`` (can be a tuple).
            blocks:
                List of K consecutive ``PairFormerBlock`` modules.
            c_s:
                Single channel dimension.
            c_z:
                Pair channel dimension.
            leading_shape:
                Leading batch/sample dimensions for example inputs.
            dtype:
                Data type for example inputs.
            warmup_iters:
                Warm-up iterations before capture.
            inplace_safe:
                Whether inplace ops are permitted (default False).
            _mask_trans:
                Whether transition outputs are masked (default True).
        """
        if bucket_N in self._entries:
            return  # already captured

        # Extract the actual sequence length from the bucket key.
        # Superblock capture keys may encode owner id, batch size, and block range.
        if isinstance(bucket_N, tuple):
            if len(bucket_N) >= 6 and bucket_N[0] == "superblock":
                actual_N = bucket_N[3]
            else:
                actual_N = bucket_N[0]
        else:
            actual_N = bucket_N

        device = next(blocks[0].parameters()).device

        s_shape = (*leading_shape, actual_N, c_s)
        z_shape = (*leading_shape, actual_N, actual_N, c_z)
        mask_shape = (*leading_shape, actual_N)
        pair_mask_shape = (*leading_shape, actual_N, actual_N)

        s = torch.randn(*s_shape, device=device, dtype=dtype) * 0.1
        z = torch.randn(*z_shape, device=device, dtype=dtype) * 0.1
        single_mask = torch.ones(*mask_shape, device=device, dtype=dtype)
        pair_mask = torch.ones(*pair_mask_shape, device=device, dtype=dtype)

        def _superblock_forward(s, z, single_mask, pair_mask):
            for block in blocks:
                s, z = block(
                    s=s,
                    z=z,
                    single_mask=single_mask,
                    pair_mask=pair_mask,
                    inplace_safe=inplace_safe,
                    _mask_trans=_mask_trans,
                )
            return s, z

        self.capture_for_module(
            bucket_N=bucket_N,
            forward_fn=_superblock_forward,
            example_kwargs={
                "s": s,
                "z": z,
                "single_mask": single_mask,
                "pair_mask": pair_mask,
            },
            warmup_iters=warmup_iters,
            output_is_tuple=True,
        )

    # ── pool memory instrumentation ──────────────────────────────────────

    def pool_bytes(self, bucket_N) -> int:
        """Return the private-pool size (bytes) for one captured entry."""
        entry = self._entries.get(bucket_N)
        if entry is None:
            return 0
        try:
            return entry.graph.pool().bytes()
        except (AttributeError, RuntimeError):
            return 0

    def total_pool_bytes(self) -> int:
        """Sum of private-pool sizes across all captured entries."""
        return sum(self.pool_bytes(k) for k in self._entries)

    # ── replay ───────────────────────────────────────────────────────────────

    def copy_inputs(self, bucket_N: int, **tensors: torch.Tensor) -> None:
        """Copy live input tensors into the static buffers for a bucket."""
        entry = self._entries.get(bucket_N)
        if entry is None:
            raise KeyError(f"No captured graph for bucket {bucket_N}. "
                           f"Available: {list(self._entries.keys())}")
        for static, key in zip(entry.static_inputs, tensors.keys()):
            src = tensors[key]
            if static.shape != src.shape:
                raise ValueError(
                    f"Shape mismatch for '{key}': static {static.shape} vs live {src.shape}"
                )
            static.copy_(src)

    def replay(self, bucket_N: int, **tensors: torch.Tensor) -> Any:
        """Copy live inputs into static buffers and replay the captured graph.

        Args:
            bucket_N: Bucket to replay.
            **tensors: Keyword arguments matching the capture signature.

        Returns:
            The captured output(s) — a single tensor or tuple of tensors.
        """
        self.copy_inputs(bucket_N, **tensors)
        entry = self._entries[bucket_N]
        entry.graph.replay()
        refs = entry.output_refs
        if len(refs) == 1:
            return refs[0]
        return tuple(refs)

    def bench_replay(self, bucket_N: int, iters: int = 100,
                     **tensors: torch.Tensor) -> float:
        """Benchmark replay latency for one bucket.

        Returns average milliseconds per replay.
        """
        self.copy_inputs(bucket_N, **tensors)
        entry = self._entries[bucket_N]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            entry.graph.replay()
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters
        return elapsed_ms

    # ── query ────────────────────────────────────────────────────────────────

    @property
    def captured_buckets(self) -> List[int]:
        return sorted(self._entries.keys())

    def has_bucket(self, bucket_N: int) -> bool:
        return bucket_N in self._entries

    def clear(self) -> None:
        """Release all captured graphs."""
        self._entries.clear()
        torch.cuda.empty_cache()

    # ── factory ──────────────────────────────────────────────────────────────

    @classmethod
    def from_sequence_histogram(
        cls,
        lengths: Sequence[int],
        num_buckets: int = 5,
        min_bucket: int = 256,
        max_bucket: int = 8192,
    ) -> GraphBucketManager:
        """Heuristically choose bucket sizes from a histogram of sequence lengths.

        Uses evenly-spaced quantiles of the length distribution, clamped to
        [min_bucket, max_bucket] and rounded to the nearest 256.
        """
        if len(lengths) == 0:
            return cls(buckets=[512, 1024, 2048])

        t = torch.tensor(sorted(lengths), dtype=torch.float32)
        quantiles = torch.linspace(0, 1, num_buckets)
        bucket_sizes = []
        for q in quantiles:
            idx = int(q * (len(t) - 1))
            val = int(t[idx].item())
            # Round up to nearest 256.
            val = ((val + 255) // 256) * 256
            val = max(min_bucket, min(val, max_bucket))
            bucket_sizes.append(val)
        # Deduplicate and ensure at least one bucket.
        bucket_sizes = sorted(set(bucket_sizes))
        if not bucket_sizes:
            bucket_sizes = [512]
        return cls(buckets=bucket_sizes)
