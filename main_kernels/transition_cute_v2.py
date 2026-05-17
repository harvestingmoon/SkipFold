"""Transition layers with an optional CuTeDSL linear backend.

These modules are drop-in compatible with OpenFold3 ReLUTransition and
SwiGLUTransition. The CuTeDSL path is inference-only and falls back to the
standard torch path whenever constraints are not met.
"""

from __future__ import annotations

from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
import torch.nn.functional as F
from ml_collections import ConfigDict

import openfold3.core.config.default_linear_init_config as lin_init
from openfold3.core.model.layers.transition import ReLUTransitionLayer, Transition
from openfold3.core.model.primitives import LayerNorm, Linear, SwiGLU

# ── FP8 transition support (optional, graceful if not importable) ────────────
try:
    from precision_policy import get_precision_policy, _linear_fp8, _FP8_AVAILABLE
except ImportError:
    _FP8_AVAILABLE = False
    get_precision_policy = None  # type: ignore[assignment]
    _linear_fp8 = None  # type: ignore[assignment]


def _resolve_tensorop_gemm():
    for module_name in (
        "utils.tensorop_gemm",
        "kernels.utils.tensorop_gemm",
        "new_kernel.kernels.utils.tensorop_gemm",
    ):
        try:
            return import_module(module_name).TensorOpGemm
        except Exception:
            continue

    module_path = Path(__file__).resolve().parent / "utils" / "tensorop_gemm.py"
    if not module_path.is_file():
        return None

    try:
        spec = spec_from_file_location("_local_tensorop_gemm_transition", module_path)
        if spec is None or spec.loader is None:
            return None
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.TensorOpGemm
    except Exception:
        return None


try:
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    TensorOpGemm = _resolve_tensorop_gemm()
    _CUTE_TRANSITION_AVAILABLE = TensorOpGemm is not None
except Exception:
    cutlass = None
    cute = None
    from_dlpack = None
    TensorOpGemm = None
    _CUTE_TRANSITION_AVAILABLE = False


_CUTEDSL_GEMM_CACHE = {}
_CUTEDSL_ATOM_LAYOUT_MNK = (2, 2, 1)


def _cutlass_dtype_for_torch(dtype: torch.dtype):
    if dtype == torch.float16:
        return cutlass.Float16
    if dtype == torch.bfloat16:
        return cutlass.BFloat16
    raise ValueError(f"Unsupported CuTeDSL dtype: {dtype}")


def _cutedsl_divisibility(dtype: torch.dtype) -> int:
    return 128 // _cutlass_dtype_for_torch(dtype).width


def _wrap_cutedsl_a(a_bmm: torch.Tensor, cutlass_dtype):
    mA = from_dlpack(a_bmm.permute(1, 2, 0), assumed_align=16)
    mA = mA.mark_layout_dynamic(leading_dim=1).mark_compact_shape_dynamic(
        mode=1,
        stride_order=(2, 0, 1),
        divisibility=(128 // cutlass_dtype.width),
    )
    mA.element_type = cutlass_dtype
    return mA


def _wrap_cutedsl_b(b_bmm: torch.Tensor, cutlass_dtype):
    mB = from_dlpack(b_bmm.permute(2, 1, 0), assumed_align=16)
    mB = mB.mark_layout_dynamic(leading_dim=0).mark_compact_shape_dynamic(
        mode=0,
        stride_order=(2, 1, 0),
        divisibility=(128 // cutlass_dtype.width),
    )
    mB.element_type = cutlass_dtype
    return mB


def _wrap_cutedsl_c(c_bmm: torch.Tensor, cutlass_dtype):
    mC = from_dlpack(c_bmm.permute(1, 2, 0), assumed_align=16)
    mC = mC.mark_layout_dynamic(leading_dim=1).mark_compact_shape_dynamic(
        mode=1,
        stride_order=(2, 0, 1),
        divisibility=(128 // cutlass_dtype.width),
    )
    mC.element_type = cutlass_dtype
    return mC


def _get_compiled_cutedsl_gemm(mA, mB, mC, dtype: torch.dtype, device: torch.device):
    cache_key = (device.index, dtype, _CUTEDSL_ATOM_LAYOUT_MNK)
    compiled = _CUTEDSL_GEMM_CACHE.get(cache_key)
    if compiled is None:
        cutlass_dtype = _cutlass_dtype_for_torch(dtype)
        gemm = TensorOpGemm(
            cutlass_dtype,
            cutlass_dtype,
            cutlass.Float32,
            _CUTEDSL_ATOM_LAYOUT_MNK,
        )
        compiled = cute.compile(gemm, mA, mB, mC)
        _CUTEDSL_GEMM_CACHE[cache_key] = compiled
    return compiled


def _can_use_cutedsl_linear(
    x: torch.Tensor,
    linear: Linear,
    use_cutedsl_linear: bool,
) -> bool:
    if not (use_cutedsl_linear and _CUTE_TRANSITION_AVAILABLE):
        return False
    if not x.is_cuda:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16):
        return False
    if torch.is_grad_enabled() or x.requires_grad:
        return False
    if torch.cuda.get_device_capability(x.device)[0] < 8:
        return False
    if x.shape[-1] != linear.weight.shape[-1]:
        return False

    div = _cutedsl_divisibility(x.dtype)
    if x.shape[-1] % div != 0:
        return False
    if linear.weight.shape[0] % div != 0:
        return False

    return True


def _linear_cutedsl(x: torch.Tensor, linear: Linear) -> torch.Tensor:
    *leading_dims, k_dim = x.shape
    out_dim = linear.weight.shape[0]

    x_2d = x.reshape(-1, k_dim).contiguous()
    a_bmm = x_2d.unsqueeze(0)
    b_bmm = linear.weight.t().contiguous().unsqueeze(0)
    c_bmm = torch.empty((1, x_2d.shape[0], out_dim), device=x.device, dtype=x.dtype)

    cutlass_dtype = _cutlass_dtype_for_torch(x.dtype)
    mA = _wrap_cutedsl_a(a_bmm, cutlass_dtype)
    mB = _wrap_cutedsl_b(b_bmm, cutlass_dtype)
    mC = _wrap_cutedsl_c(c_bmm, cutlass_dtype)

    compiled = _get_compiled_cutedsl_gemm(mA, mB, mC, x.dtype, x.device)
    compiled(mA, mB, mC)

    y = c_bmm.squeeze(0)
    if linear.bias is not None:
        y = y + linear.bias.to(device=y.device, dtype=y.dtype)

    return y.reshape(*leading_dims, out_dim)


class ReLUTransitionV2(Transition):
    """ReLU transition with optional CuTeDSL and FP8 linear paths.

    Priority: FP8 > CuTeDSL > standard torch.
    """

    def __init__(
        self,
        c_in: int,
        n: int,
        linear_init_params: ConfigDict = lin_init.relu_transition_init,
        use_cutedsl_linear: bool = False,
        use_fp8_linear: bool = False,
    ):
        super().__init__()

        self.c_in = c_in
        self.n = n
        self.use_cutedsl_linear = use_cutedsl_linear and _CUTE_TRANSITION_AVAILABLE
        self.use_fp8_linear = use_fp8_linear and _FP8_AVAILABLE

        self.layer_norm = LayerNorm(self.c_in)
        self.transition_mlp = ReLUTransitionLayer(
            num_relu_layers=1,
            c_in=self.c_in,
            n=self.n,
            linear_init_params=linear_init_params,
        )

    def _transition(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)

        linear_in = self.transition_mlp.layers[0][0]
        linear_out = self.transition_mlp.linear_out

        # 1. FP8 path (highest priority for transition GEMMs)
        if self.use_fp8_linear and _linear_fp8 is not None:
            policy = get_precision_policy()
            if policy.fp8_enabled:
                with policy.transition_fp8_context():
                    x = _linear_fp8(
                        x, linear_in.weight, linear_in.bias,
                        accumulate_dtype=policy.accumulate_dtype,
                    )
                    x = F.relu(x)
                    x = _linear_fp8(
                        x, linear_out.weight, linear_out.bias,
                        accumulate_dtype=policy.accumulate_dtype,
                    )
                    x = x * mask
                    return x

        # 2. CuTeDSL path
        if _can_use_cutedsl_linear(x, linear_in, self.use_cutedsl_linear):
            x = _linear_cutedsl(x, linear_in)
            x = F.relu(x)
            x = _linear_cutedsl(x, linear_out)
            x = x * mask
            return x

        # 3. Standard torch path
        return self.transition_mlp(x=x, mask=mask)


class SwiGLUTransitionV2(Transition):
    """SwiGLU transition with optional CuTeDSL and FP8 linear paths.

    Priority: FP8 > CuTeDSL > standard torch.
    """

    def __init__(
        self,
        c_in: int,
        n: int,
        linear_init_params: ConfigDict = lin_init.swiglu_transition_init,
        use_cutedsl_linear: bool = False,
        use_fp8_linear: bool = False,
    ):
        super().__init__()

        self.c_in = c_in
        self.n = n
        self.use_cutedsl_linear = use_cutedsl_linear and _CUTE_TRANSITION_AVAILABLE
        self.use_fp8_linear = use_fp8_linear and _FP8_AVAILABLE

        self.layer_norm = LayerNorm(self.c_in)
        self.swiglu = SwiGLU(
            self.c_in,
            self.n * self.c_in,
            linear_init_params=linear_init_params.swiglu,
        )
        self.linear_out = Linear(
            self.n * self.c_in,
            c_in,
            **linear_init_params.linear_out,
        )

    def _transition(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)

        # 1. FP8 path (highest priority for transition GEMMs)
        if self.use_fp8_linear and _linear_fp8 is not None:
            policy = get_precision_policy()
            if policy.fp8_enabled:
                with policy.transition_fp8_context():
                    x_a = _linear_fp8(
                        x, self.swiglu.linear_a.weight, self.swiglu.linear_a.bias,
                        accumulate_dtype=policy.accumulate_dtype,
                    )
                    x_b = _linear_fp8(
                        x, self.swiglu.linear_b.weight, self.swiglu.linear_b.bias,
                        accumulate_dtype=policy.accumulate_dtype,
                    )
                    x = F.silu(x_a) * x_b
                    x = _linear_fp8(
                        x, self.linear_out.weight, self.linear_out.bias,
                        accumulate_dtype=policy.accumulate_dtype,
                    )
                    x = x * mask
                    return x

        # 2. CuTeDSL path
        can_use_cutedsl = (
            _can_use_cutedsl_linear(x, self.swiglu.linear_a, self.use_cutedsl_linear)
            and _can_use_cutedsl_linear(x, self.swiglu.linear_b, self.use_cutedsl_linear)
        )
        if can_use_cutedsl:
            x_a = _linear_cutedsl(x, self.swiglu.linear_a)
            x_b = _linear_cutedsl(x, self.swiglu.linear_b)
            x = F.silu(x_a) * x_b
            if _can_use_cutedsl_linear(x, self.linear_out, self.use_cutedsl_linear):
                x = _linear_cutedsl(x, self.linear_out)
            else:
                x = self.linear_out(x)
            x = x * mask
            return x

        # 3. Standard torch path
        x = self.swiglu(x)
        x = self.linear_out(x)
        x = x * mask
        return x


__all__ = ["ReLUTransitionV2", "SwiGLUTransitionV2"]
