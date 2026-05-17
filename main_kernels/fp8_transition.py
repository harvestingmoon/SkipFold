"""
FP8 Transition module — drop-in replacement for Pairformer transition layers.

Only the GEMMs inside the transition MLP are cast to FP8.  Every other
operation — LayerNorm, activation (ReLU / SiLU), mask multiply, residual
add — stays in the module's default dtype (BF16/FP16).

Architecture (ReLU):
    x (bf16) → LayerNorm (bf16) → Linear_fp8 (fp8 GEMM) → ReLU (bf16)
                                  → Linear_fp8 (fp8 GEMM) → *mask (bf16) → out

Architecture (SwiGLU):
    x (bf16) → LayerNorm (bf16) → Linear_a_fp8 (fp8 GEMM) → SiLU (bf16)
                                  Linear_b_fp8 (fp8 GEMM) → * gate
                                  → Linear_out (fp8 GEMM or bf16) → *mask → out

The module is inference-only and mimics the interface of openfold3's
ReLUTransition / SwiGLUTransition so it can be swapped in with minimal
changes to the block construction path.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from precision_policy import (
    PrecisionPolicy,
    _FP8_AVAILABLE,
    _linear_fp8,
    get_precision_policy,
)


class FP8Linear(nn.Module):
    """Linear layer that optionally uses FP8 for the forward GEMM.

    Wraps a standard nn.Linear.  When the precision policy enables FP8
    transitions, the forward pass casts inputs and weights to FP8 for the
    matmul and accumulates in ``accumulate_dtype`` (default fp32) before
    casting back to the original dtype.

    If FP8 is disabled or unavailable, this is identical to a normal Linear.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias,
                                device=device, dtype=dtype)
        self._fp8_weight: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        policy = get_precision_policy()
        if not policy.fp8_enabled:
            return self.linear(x)
        return _linear_fp8(
            x,
            self.linear.weight,
            self.linear.bias,
            accumulate_dtype=policy.accumulate_dtype,
        )

    # Delegate attribute access for weight/bias compatibility with checkpoint loads.
    @property
    def weight(self):
        return self.linear.weight

    @property
    def bias(self):
        return self.linear.bias


# ══════════════════════════════════════════════════════════════════════════════
# Drop-in transition modules
# ══════════════════════════════════════════════════════════════════════════════

class FP8ReLUTransition(nn.Module):
    """ReLU transition with FP8 GEMMs, BF16 everything else.

    Compatible with openfold3's ``Transition`` interface::

        x = module(x, mask=mask)
    """

    def __init__(
        self,
        c_in: int,
        n: int,
        use_fp8: bool = True,
    ):
        super().__init__()
        self.c_in = c_in
        self.n = n
        self.use_fp8 = use_fp8 and _FP8_AVAILABLE

        # LayerNorm always in BF16/FP16.
        self.layer_norm = nn.LayerNorm(c_in)

        # First linear: c_in → n*c_in
        linear_in_cls = FP8Linear if self.use_fp8 else nn.Linear
        self.linear_in = linear_in_cls(c_in, n * c_in, bias=False)

        # Second linear: n*c_in → c_in
        linear_out_cls = FP8Linear if self.use_fp8 else nn.Linear
        self.linear_out = linear_out_cls(n * c_in, c_in, bias=False)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 1. LayerNorm — always in original dtype
        x = self.layer_norm(x)

        # 2. Linear_in + ReLU (activation in original dtype)
        x = self.linear_in(x)
        x = F.relu(x)

        # 3. Linear_out
        x = self.linear_out(x)

        # 4. Mask (after all GEMMs and activations)
        if mask is not None:
            x = x * mask

        return x


class FP8SwiGLUTransition(nn.Module):
    """SwiGLU transition with FP8 GEMMs, BF16 everything else.

    Compatible with openfold3's ``Transition`` interface::

        x = module(x, mask=mask)
    """

    def __init__(
        self,
        c_in: int,
        n: int,
        use_fp8: bool = True,
    ):
        super().__init__()
        self.c_in = c_in
        self.n = n
        self.use_fp8 = use_fp8 and _FP8_AVAILABLE

        # LayerNorm always in BF16/FP16.
        self.layer_norm = nn.LayerNorm(c_in)

        # SwiGLU: a, b projections
        linear_cls = FP8Linear if self.use_fp8 else nn.Linear
        self.linear_a = linear_cls(c_in, n * c_in, bias=False)
        self.linear_b = linear_cls(c_in, n * c_in, bias=False)

        # Output projection: may stay in BF16 if FP8 is too aggressive
        self.linear_out = linear_cls(n * c_in, c_in, bias=False)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 1. LayerNorm
        x = self.layer_norm(x)

        # 2. SwiGLU: SiLU(a) * b  (activation in original dtype)
        a = self.linear_a(x)
        b = self.linear_b(x)
        x = F.silu(a) * b

        # 3. Output projection
        x = self.linear_out(x)

        # 4. Mask
        if mask is not None:
            x = x * mask

        return x


# ══════════════════════════════════════════════════════════════════════════════
# Convenience factory
# ══════════════════════════════════════════════════════════════════════════════

def make_fp8_transition(
    transition_type: str,
    c_in: int,
    n: int,
    use_fp8: bool = True,
) -> nn.Module:
    """Create an FP8 transition module matching the given type.

    Args:
        transition_type: ``"relu"`` or ``"swiglu"``.
        c_in: Input / output channel dimension.
        n: Expansion factor (hidden = n * c_in).
        use_fp8: Whether to use FP8 for the GEMMs.

    Returns:
        An ``nn.Module`` with a ``forward(x, mask)`` signature.
    """
    t = transition_type.lower()
    if t == "relu":
        return FP8ReLUTransition(c_in, n, use_fp8=use_fp8)
    elif t in ("swiglu", "sigmoid"):
        return FP8SwiGLUTransition(c_in, n, use_fp8=use_fp8)
    else:
        raise ValueError(f"Unknown transition type: {transition_type}")
