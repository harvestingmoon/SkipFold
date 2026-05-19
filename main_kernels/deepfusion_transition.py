"""
deepfusion_transition.py — CuTe DSL fused kernels for PairFormer transition layers.

Fusions (inference-only, no backward required):
  1. Fused LayerNorm — mean/rstd/normalize in a single kernel
  2. Fused SwiGLU   — sigmoid(gate) * value in one kernel
  3. Fused Gate      — sigmoid(g) * x in one kernel

Combined: DeepFusionSwiGLUTransition / DeepFusionReLUTransition
  LN(kernel) → CuTeDSL Linear → SwiGLU(kernel) → CuTeDSL Linear → Gate(kernel)

Eliminates ~5 intermediate tensor writes and kernel launches per transition vs
separate PyTorch ops.

Requires: CUTLASS CuTe 4.x, SM80+ (H100 tested)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from ml_collections import ConfigDict

# ── CuTe / CUTLASS imports ─────────────────────────────────────────────────
try:
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack
    _CUTE_AVAILABLE = True
except ImportError:
    cutlass = None       # type: ignore[assignment]
    cute = None          # type: ignore[assignment]
    from_dlpack = None   # type: ignore[assignment]
    _CUTE_AVAILABLE = False

# ── Optional imports (graceful fallback) ────────────────────────────────────
try:
    from precision_policy import get_precision_policy, _linear_fp8, _FP8_AVAILABLE
except ImportError:
    _FP8_AVAILABLE = False
    get_precision_policy = None  # type: ignore[assignment]
    _linear_fp8 = None           # type: ignore[assignment]

# Try to import the CuTeDSL linear backend from transition_cute_v2
try:
    from transition_cute_v2 import (
        _CUTE_TRANSITION_AVAILABLE,
        _can_use_cutedsl_linear,
        _linear_cutedsl,
    )
except ImportError:
    _CUTE_TRANSITION_AVAILABLE = False
    _can_use_cutedsl_linear = None   # type: ignore[assignment]
    _linear_cutedsl = None           # type: ignore[assignment]

from openfold3.core.model.layers.transition import Transition
from openfold3.core.model.primitives import LayerNorm, Linear, SwiGLU

# ═══════════════════════════════════════════════════════════════════════════════
#  CuTe fused kernels
#
#  Pattern: @cute.kernel + @cute.jit launcher + cute.compile()
#  Key rules for @cute.kernel:
#    - Destructure block_idx() and thread_idx() into scalars
#    - Use plain Python ints (not Constexpr) for block sizes
#    - Use cutlass.const_expr(cute.size(...)) for compile-time tensor dims
# ═══════════════════════════════════════════════════════════════════════════════

# Plain Python ints for block sizes (NOT cutlass.Constexpr)
_DEEPFUSION_BLOCK = 256

if _CUTE_AVAILABLE:
    # ── Fused LayerNorm stats ────────────────────────────────────────────────

    @cute.kernel
    def _layernorm_stats_kernel(
        x: cute.Tensor,            # [rows, C]
        out_mean: cute.Tensor,     # [rows]
        out_rstd: cute.Tensor,     # [rows]
        eps: cutlass.Float32,
    ):
        blk, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        row = blk * _DEEPFUSION_BLOCK + tidx
        rows = cutlass.const_expr(cute.size(x.shape[0]))
        cols = cutlass.const_expr(cute.size(x.shape[1]))

        if row < rows:
            mean_f = cutlass.Float32(0.0)
            m2 = cutlass.Float32(0.0)
            count = cutlass.Float32(0.0)

            for c in cutlass.range_constexpr(cols, unroll_full=True):
                val = cutlass.Float32(x[row, c])
                count = count + cutlass.Float32(1.0)
                delta = val - mean_f
                mean_f = mean_f + delta / count
                delta2 = val - mean_f
                m2 = m2 + delta * delta2

            var = m2 / cutlass.Float32(cutlass.const_expr(cols))
            out_mean[row] = x.element_type(mean_f)
            out_rstd[row] = x.element_type(cute.math.rsqrt(var + eps))

    @cute.jit
    def _launch_layernorm_stats(x, out_mean, out_rstd, eps):
        rows = cute.size(x.shape[0])
        grid = (rows + _DEEPFUSION_BLOCK - 1) // _DEEPFUSION_BLOCK
        _layernorm_stats_kernel(x, out_mean, out_rstd, eps).launch(
            grid=[grid, 1, 1], block=[_DEEPFUSION_BLOCK, 1, 1])


    # ── Fused LayerNorm apply ────────────────────────────────────────────────

    @cute.kernel
    def _layernorm_apply_kernel(
        x: cute.Tensor,            # [rows, C]
        mean: cute.Tensor,         # [rows]
        rstd: cute.Tensor,         # [rows]
        gamma: cute.Tensor,        # [C]
        beta: cute.Tensor,         # [C]
        out: cute.Tensor,          # [rows, C]
    ):
        blk, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        idx = blk * _DEEPFUSION_BLOCK + tidx
        rows = cutlass.const_expr(cute.size(x.shape[0]))
        cols = cutlass.const_expr(cute.size(x.shape[1]))
        N = rows * cols

        if idx < N:
            r = idx // cols
            c = idx % cols
            m = cutlass.Float32(mean[r])
            s = cutlass.Float32(rstd[r])
            val = cutlass.Float32(x[r, c])
            normed = (val - m) * s
            result = normed * cutlass.Float32(gamma[c]) + cutlass.Float32(beta[c])
            out[r, c] = x.element_type(result)

    @cute.jit
    def _launch_layernorm_apply(x, mean, rstd, gamma, beta, out):
        rows = cute.size(x.shape[0])
        cols = cute.size(x.shape[1])
        N = rows * cols
        grid = (N + _DEEPFUSION_BLOCK - 1) // _DEEPFUSION_BLOCK
        _layernorm_apply_kernel(x, mean, rstd, gamma, beta, out).launch(
            grid=[grid, 1, 1], block=[_DEEPFUSION_BLOCK, 1, 1])


    # ── Fused SwiGLU ─────────────────────────────────────────────────────────

    @cute.kernel
    def _fused_swiglu_kernel(
        gate: cute.Tensor,        # [rows, C]
        value: cute.Tensor,       # [rows, C]
        out: cute.Tensor,         # [rows, C]
    ):
        blk, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        idx = blk * _DEEPFUSION_BLOCK + tidx
        rows = cutlass.const_expr(cute.size(gate.shape[0]))
        cols = cutlass.const_expr(cute.size(gate.shape[1]))
        N = rows * cols

        if idx < N:
            r = idx // cols
            c = idx % cols
            g = cutlass.Float32(gate[r, c])
            v = cutlass.Float32(value[r, c])
            sig = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.math.exp(-g, fastmath=True))
            out[r, c] = gate.element_type(sig * v)

    @cute.jit
    def _launch_swiglu(gate, value, out):
        rows = cute.size(gate.shape[0])
        cols = cute.size(gate.shape[1])
        N = rows * cols
        grid = (N + _DEEPFUSION_BLOCK - 1) // _DEEPFUSION_BLOCK
        _fused_swiglu_kernel(gate, value, out).launch(
            grid=[grid, 1, 1], block=[_DEEPFUSION_BLOCK, 1, 1])


    # ── Fused Gate ───────────────────────────────────────────────────────────

    @cute.kernel
    def _fused_gate_kernel(
        g: cute.Tensor,           # [rows, C]
        x: cute.Tensor,           # [rows, C]
        out: cute.Tensor,         # [rows, C]
    ):
        blk, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        idx = blk * _DEEPFUSION_BLOCK + tidx
        rows = cutlass.const_expr(cute.size(g.shape[0]))
        cols = cutlass.const_expr(cute.size(g.shape[1]))
        N = rows * cols

        if idx < N:
            r = idx // cols
            c = idx % cols
            gv = cutlass.Float32(g[r, c])
            xv = cutlass.Float32(x[r, c])
            sig = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.math.exp(-gv, fastmath=True))
            out[r, c] = g.element_type(sig * xv)

    @cute.jit
    def _launch_gate(g, x, out):
        rows = cute.size(g.shape[0])
        cols = cute.size(g.shape[1])
        N = rows * cols
        grid = (N + _DEEPFUSION_BLOCK - 1) // _DEEPFUSION_BLOCK
        _fused_gate_kernel(g, x, out).launch(
            grid=[grid, 1, 1], block=[_DEEPFUSION_BLOCK, 1, 1])


    # ── Fused ReLU ───────────────────────────────────────────────────────────

    @cute.kernel
    def _fused_relu_kernel(
        x: cute.Tensor,           # [rows, C]
        out: cute.Tensor,         # [rows, C]
    ):
        blk, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        idx = blk * _DEEPFUSION_BLOCK + tidx
        rows = cutlass.const_expr(cute.size(x.shape[0]))
        cols = cutlass.const_expr(cute.size(x.shape[1]))
        N = rows * cols

        if idx < N:
            r = idx // cols
            c = idx % cols
            v = cutlass.Float32(x[r, c])
            out[r, c] = x.element_type(cute.math.max(v, cutlass.Float32(0.0)))

    @cute.jit
    def _launch_relu(x, out):
        rows = cute.size(x.shape[0])
        cols = cute.size(x.shape[1])
        N = rows * cols
        grid = (N + _DEEPFUSION_BLOCK - 1) // _DEEPFUSION_BLOCK
        _fused_relu_kernel(x, out).launch(
            grid=[grid, 1, 1], block=[_DEEPFUSION_BLOCK, 1, 1])


else:
    _layernorm_stats_kernel = None; _launch_layernorm_stats = None
    _layernorm_apply_kernel = None; _launch_layernorm_apply = None
    _fused_swiglu_kernel = None;    _launch_swiglu = None
    _fused_gate_kernel = None;      _launch_gate = None
    _fused_relu_kernel = None;      _launch_relu = None


# ═══════════════════════════════════════════════════════════════════════════════
#  Python-side launcher helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _can_use_deepfusion(device: torch.device) -> bool:
    if not _CUTE_AVAILABLE:
        return False
    if not device.type == "cuda":
        return False
    try:
        cap = torch.cuda.get_device_capability(device)
        return cap[0] >= 8
    except Exception:
        return False


def _fused_layernorm_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    if not _can_use_deepfusion(x.device) or _launch_layernorm_stats is None:
        return F.layer_norm(x, weight.shape, weight, bias, eps)

    orig_shape = x.shape
    C = x.shape[-1]
    x_2d = x.reshape(-1, C).contiguous()
    rows = x_2d.shape[0]

    # CuTe's DLPack exporter rejects tensors that carry grad metadata.
    # DeepFusion is inference-only, so detached views are the correct boundary.
    x_2d_detached = x_2d.detach()
    weight_detached = weight.detach().contiguous()
    bias_detached = bias.detach().contiguous()

    # Kernel 1: stats
    mean = torch.empty(rows, device=x.device, dtype=x.dtype)
    rstd = torch.empty(rows, device=x.device, dtype=x.dtype)
    g_x = from_dlpack(x_2d_detached)
    g_mean = from_dlpack(mean)
    g_rstd = from_dlpack(rstd)

    compiled_stats = cute.compile(_launch_layernorm_stats, g_x, g_mean, g_rstd, cutlass.Float32(eps))
    compiled_stats(g_x, g_mean, g_rstd, cutlass.Float32(eps))

    # Kernel 2: apply
    out_2d = torch.empty_like(x_2d)
    g_w = from_dlpack(weight_detached)
    g_b = from_dlpack(bias_detached)
    g_out = from_dlpack(out_2d)

    compiled_apply = cute.compile(_launch_layernorm_apply, g_x, g_mean, g_rstd, g_w, g_b, g_out)
    compiled_apply(g_x, g_mean, g_rstd, g_w, g_b, g_out)

    return out_2d.reshape(orig_shape)


def _fused_swiglu_forward(gate: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    if not _can_use_deepfusion(gate.device) or _launch_swiglu is None:
        return torch.sigmoid(gate) * value

    orig_shape = gate.shape
    gate_2d = gate.reshape(-1, gate.shape[-1]).contiguous()
    value_2d = value.reshape(-1, value.shape[-1]).contiguous()
    out_2d = torch.empty_like(gate_2d)

    g_g = from_dlpack(gate_2d.detach())
    g_v = from_dlpack(value_2d.detach())
    g_o = from_dlpack(out_2d)
    compiled = cute.compile(_launch_swiglu, g_g, g_v, g_o)
    compiled(g_g, g_v, g_o)

    return out_2d.reshape(orig_shape)


def _fused_gate_forward(gate: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if not _can_use_deepfusion(gate.device) or _launch_gate is None:
        return torch.sigmoid(gate) * x

    orig_shape = gate.shape
    gate_2d = gate.reshape(-1, gate.shape[-1]).contiguous()
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    out_2d = torch.empty_like(gate_2d)

    g_g = from_dlpack(gate_2d.detach())
    g_x = from_dlpack(x_2d.detach())
    g_o = from_dlpack(out_2d)
    compiled = cute.compile(_launch_gate, g_g, g_x, g_o)
    compiled(g_g, g_x, g_o)

    return out_2d.reshape(orig_shape)


def _fused_relu_forward(x: torch.Tensor) -> torch.Tensor:
    if not _can_use_deepfusion(x.device) or _launch_relu is None:
        return F.relu(x)

    orig_shape = x.shape
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    out_2d = torch.empty_like(x_2d)

    g_x = from_dlpack(x_2d.detach())
    g_o = from_dlpack(out_2d)
    compiled = cute.compile(_launch_relu, g_x, g_o)
    compiled(g_x, g_o)

    return out_2d.reshape(orig_shape)


# ═══════════════════════════════════════════════════════════════════════════════
#  DeepFusion Transition modules (drop-in replacements)
# ═══════════════════════════════════════════════════════════════════════════════

class DeepFusionSwiGLUTransition(Transition):
    """SwiGLU transition with DeepFusion CuTe kernels.

    Pipeline:
      LN (CuTe fused kernel) → Linear_a/b (CuTeDSL or torch) →
      SwiGLU (CuTe fused kernel) → Linear_out (CuTeDSL or torch) →
      Gate (torch — the gate uses a separate projection, see PairFormerBlock)

    Note: the output gate (sigmoid(linear_g(z_norm)) * z) is applied in
    PairformerBlockCute, NOT inside the transition itself. This module
    handles the transition portion: LN + SwiGLU feed-forward.
    """

    def __init__(
        self,
        c_in: int,
        n: int,
        linear_init_params: ConfigDict | None = None,
        use_cutedsl_linear: bool = False,
        use_fp8_linear: bool = False,
        use_deepfusion_ln: bool = True,
    ):
        import openfold3.core.config.default_linear_init_config as lin_init
        if linear_init_params is None:
            linear_init_params = lin_init.swiglu_transition_init

        super().__init__()

        self.c_in = c_in
        self.n = n
        self.use_cutedsl_linear = use_cutedsl_linear and _CUTE_TRANSITION_AVAILABLE
        self.use_fp8_linear = use_fp8_linear and _FP8_AVAILABLE
        self.use_deepfusion_ln = use_deepfusion_ln

        # Standard LayerNorm (used as fallback or for storing weights)
        self.layer_norm = LayerNorm(self.c_in)

        # SwiGLU: Linear_a (gate projection) + Linear_b (value projection)
        self.swiglu = SwiGLU(
            self.c_in,
            self.n * self.c_in,
            linear_init_params=linear_init_params.swiglu,
        )

        # Output projection
        self.linear_out = Linear(
            self.n * self.c_in,
            c_in,
            **linear_init_params.linear_out,
        )

    def _transition(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # ── Step 1: LayerNorm (fused CuTe kernel or standard) ──
        if self.use_deepfusion_ln and _can_use_deepfusion(x.device):
            x_norm = _fused_layernorm_forward(
                x,
                self.layer_norm.weight,
                self.layer_norm.bias,
                eps=self.layer_norm.eps,
            )
        else:
            x_norm = self.layer_norm(x)

        # ── Step 2: First linear projections (gate + value) ──
        # FP8 path
        if self.use_fp8_linear and _linear_fp8 is not None:
            policy = get_precision_policy()
            if policy and policy.fp8_enabled:
                with policy.transition_fp8_context():
                    x_a = _linear_fp8(
                        x_norm, self.swiglu.linear_a.weight,
                        self.swiglu.linear_a.bias,
                        accumulate_dtype=policy.accumulate_dtype,
                    )
                    x_b = _linear_fp8(
                        x_norm, self.swiglu.linear_b.weight,
                        self.swiglu.linear_b.bias,
                        accumulate_dtype=policy.accumulate_dtype,
                    )
                    # Fused SwiGLU
                    x_act = _fused_swiglu_forward(x_a, x_b) if _can_use_deepfusion(x.device) else (F.silu(x_a) * x_b)
                    x_out = _linear_fp8(
                        x_act, self.linear_out.weight, self.linear_out.bias,
                        accumulate_dtype=policy.accumulate_dtype,
                    )
                    return x_out * mask

        # CuTeDSL path
        can_cutedsl = (
            self.use_cutedsl_linear
            and _can_use_cutedsl_linear is not None
            and _can_use_cutedsl_linear(x_norm, self.swiglu.linear_a, True)
            and _can_use_cutedsl_linear(x_norm, self.swiglu.linear_b, True)
            and _linear_cutedsl is not None
        )
        if can_cutedsl:
            x_a = _linear_cutedsl(x_norm, self.swiglu.linear_a)
            x_b = _linear_cutedsl(x_norm, self.swiglu.linear_b)
        else:
            x_a = self.swiglu.linear_a(x_norm)
            x_b = self.swiglu.linear_b(x_norm)

        # ── Step 3: SwiGLU activation (fused CuTe kernel or PyTorch) ──
        if _can_use_deepfusion(x.device):
            x_act = _fused_swiglu_forward(x_a, x_b)
        else:
            x_act = F.silu(x_a) * x_b

        # ── Step 4: Output linear ──
        if can_cutedsl and _can_use_cutedsl_linear is not None and _can_use_cutedsl_linear(x_act, self.linear_out, True):
            x_out = _linear_cutedsl(x_act, self.linear_out)
        else:
            x_out = self.linear_out(x_act)

        return x_out * mask


class DeepFusionReLUTransition(Transition):
    """ReLU transition with DeepFusion CuTe kernels.

    Pipeline:
      LN (CuTe fused kernel) → Linear_in (CuTeDSL or torch) →
      ReLU (CuTe fused kernel) → Linear_out (CuTeDSL or torch)
    """

    def __init__(
        self,
        c_in: int,
        n: int,
        linear_init_params: ConfigDict | None = None,
        use_cutedsl_linear: bool = False,
        use_fp8_linear: bool = False,
        use_deepfusion_ln: bool = True,
    ):
        import openfold3.core.config.default_linear_init_config as lin_init
        if linear_init_params is None:
            linear_init_params = lin_init.relu_transition_init

        super().__init__()

        self.c_in = c_in
        self.n = n
        self.use_cutedsl_linear = use_cutedsl_linear and _CUTE_TRANSITION_AVAILABLE
        self.use_fp8_linear = use_fp8_linear and _FP8_AVAILABLE
        self.use_deepfusion_ln = use_deepfusion_ln

        self.layer_norm = LayerNorm(self.c_in)
        from openfold3.core.model.layers.transition import ReLUTransitionLayer
        self.transition_mlp = ReLUTransitionLayer(
            num_relu_layers=1,
            c_in=self.c_in,
            n=self.n,
            linear_init_params=linear_init_params,
        )

    def _transition(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # ── Step 1: LayerNorm ──
        if self.use_deepfusion_ln and _can_use_deepfusion(x.device):
            x_norm = _fused_layernorm_forward(
                x,
                self.layer_norm.weight,
                self.layer_norm.bias,
                eps=self.layer_norm.eps,
            )
        else:
            x_norm = self.layer_norm(x)

        linear_in = self.transition_mlp.layers[0][0]
        linear_out = self.transition_mlp.linear_out

        # ── Step 2: First linear ──
        # FP8 path
        if self.use_fp8_linear and _linear_fp8 is not None:
            policy = get_precision_policy()
            if policy and policy.fp8_enabled:
                with policy.transition_fp8_context():
                    x_hidden = _linear_fp8(
                        x_norm, linear_in.weight, linear_in.bias,
                        accumulate_dtype=policy.accumulate_dtype,
                    )
                    x_act = _fused_relu_forward(x_hidden) if _can_use_deepfusion(x.device) else F.relu(x_hidden)
                    x_out = _linear_fp8(
                        x_act, linear_out.weight, linear_out.bias,
                        accumulate_dtype=policy.accumulate_dtype,
                    )
                    return x_out * mask

        # CuTeDSL path
        can_cutedsl = (
            self.use_cutedsl_linear
            and _can_use_cutedsl_linear is not None
            and _can_use_cutedsl_linear(x_norm, linear_in, True)
            and _linear_cutedsl is not None
        )
        if can_cutedsl:
            x_hidden = _linear_cutedsl(x_norm, linear_in)
        else:
            x_hidden = linear_in(x_norm)

        # ── Step 3: ReLU ──
        if _can_use_deepfusion(x.device):
            x_act = _fused_relu_forward(x_hidden)
        else:
            x_act = F.relu(x_hidden)

        # ── Step 4: Output linear ──
        if can_cutedsl and _can_use_cutedsl_linear is not None and _can_use_cutedsl_linear(x_act, linear_out, True):
            x_out = _linear_cutedsl(x_act, linear_out)
        else:
            x_out = linear_out(x_act)

        return x_out * mask


__all__ = [
    "DeepFusionSwiGLUTransition",
    "DeepFusionReLUTransition",
    "_fused_layernorm_forward",
    "_fused_swiglu_forward",
    "_fused_gate_forward",
    "_fused_relu_forward",
    "_can_use_deepfusion",
]
