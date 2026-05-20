"""Warm-Start Recycling: skip early blocks in later recycling iterations.

Key insight: later recycling iterations start from a well-refined z.
The first few blocks of each iteration contribute less as refinement
progresses. This algorithm runs fewer blocks in later iterations.

Algorithm:
  Iter 0:  48 blocks (full refinement, no warm start)
  Iter 1:  skip blocks 1-12, run blocks 13-48 (36 blocks)
  Iter 2:  skip blocks 1-24, run blocks 25-48 (24 blocks)
  Iter 3:  skip blocks 1-24, run blocks 25-48 (24 blocks)
  Total:   48 + 36 + 24 + 24 = 132 blocks vs 192 = 31% savings

Supports OF3_INVERT_SKIP=true for negative-control ablation:
instead of skipping the first N blocks (forward skip), skip the
last N blocks. This tests whether early-layer redundancy is unique
to warm-start recycling or a generic architectural property.

Uses functools.partial pre-baking (same pattern as original PairFormerStack)
to avoid per-block kwargs dict creation overhead.
"""

import os
import torch
import torch.nn as nn
from functools import partial


def apply_warmstart_recycling(
    skip_schedule: tuple[int, ...] = (0, 12, 24, 24),
) -> None:
    """Patch PairFormerStack to support warm-start recycling.

    Args:
        skip_schedule: number of blocks to skip per recycling iteration.
    """
    from openfold3.core.model.latent.pairformer import PairFormerStack
    from openfold3.core.utils.checkpointing import checkpoint_blocks

    _orig_forward = PairFormerStack.forward

    # Store the schedule on the class for external access
    PairFormerStack._warmstart_schedule = skip_schedule

    def _warmstart_forward(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        single_mask: torch.Tensor,
        pair_mask: torch.Tensor,
        chunk_size=None,
        use_deepspeed_evo_attention=False,
        use_cueq_triangle_kernels=False,
        use_triton_triangle_kernels=False,
        use_lma=False,
        inplace_safe=False,
        _mask_trans=True,
    ):
        # Only activate on large stacks (trunk = 48 blocks).
        # Small stacks (MSA, template, head = 2-8 blocks) run unmodified.
        if len(self.blocks) < 20:
            return _orig_forward(
                self, s=s, z=z, single_mask=single_mask, pair_mask=pair_mask,
                chunk_size=chunk_size,
                use_deepspeed_evo_attention=use_deepspeed_evo_attention,
                use_cueq_triangle_kernels=use_cueq_triangle_kernels,
                use_triton_triangle_kernels=use_triton_triangle_kernels,
                use_lma=use_lma, inplace_safe=inplace_safe,
                _mask_trans=_mask_trans,
            )

        # Per-stack counter — scoped to this PairFormerStack instance
        if not hasattr(self, '_warmstart_count'):
            self._warmstart_count = 0
        iteration = self._warmstart_count
        self._warmstart_count += 1

        # Use stored schedule
        schedule = getattr(PairFormerStack, '_warmstart_schedule', skip_schedule)
        if iteration < len(schedule):
            skip = schedule[iteration]
        else:
            skip = schedule[-1] if schedule else 0

        total = len(self.blocks)
        # ── Determine skip direction ──────────────────────────────────
        # OF3_INVERT_SKIP=true → skip LAST N blocks (negative control).
        # Default → skip FIRST N blocks (warm-start recycling).
        invert_skip = os.environ.get("OF3_INVERT_SKIP", "").lower() in ("1", "true", "yes")

        if invert_skip:
            # Inverted: skip last 'skip' blocks, keep first (total - skip).
            # Always keep at least 8 blocks as a floor.
            end = max(total - skip, 8)
            block_range = f"blocks[0:{end}] (inverted, skip last {skip})"
        else:
            # Forward: skip first 'skip' blocks, keep last (total - skip).
            # Always keep at least 8 blocks as a floor.
            start = min(skip, total - 8)
            end = total
            block_range = f"blocks[{start}:{total}] (skip first {skip})"

        # ── Use the original _prep_blocks for efficient partial objects ──
        all_blocks = self._prep_blocks(
            s=s, z=z,
            single_mask=single_mask,
            pair_mask=pair_mask,
            chunk_size=chunk_size,
            use_deepspeed_evo_attention=use_deepspeed_evo_attention,
            use_cueq_triangle_kernels=use_cueq_triangle_kernels,
            use_triton_triangle_kernels=use_triton_triangle_kernels,
            use_lma=use_lma,
            inplace_safe=inplace_safe,
            _mask_trans=_mask_trans,
        )

        # Select the active block range
        if invert_skip:
            active_blocks = all_blocks[:end]
        else:
            active_blocks = all_blocks[start:end]

        blocks_per_ckpt = self.blocks_per_ckpt
        if not torch.is_grad_enabled():
            blocks_per_ckpt = None

        s, z = checkpoint_blocks(
            active_blocks,
            args=(s, z),
            blocks_per_ckpt=blocks_per_ckpt,
            use_reentrant=self.use_reentrant,
        )

        return s, z

    PairFormerStack.forward = _warmstart_forward
    total_blocks = sum(48 - min(s, 48 - 8) for s in skip_schedule)
    print(f"[warmstart] Recycling warm-start ENABLED "
          f"(skip_schedule={skip_schedule}, "
          f"effective total: {total_blocks} blocks vs 192 = {total_blocks/192*100:.0f}%)")

