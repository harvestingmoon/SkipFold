"""
Precision policy for OpenFold3 Pairformer inference.

Defines an exclusion-first contract: TMU gating, TMU combine, triangle attention
logits, single attention logits, softmax, masks, layernorms, and residual adds
stay in BF16/FP16.  FP8 is only allowed inside transition (feed-forward) GEMMs,
with BF16 module boundaries and BF16 or FP32 accumulation.

Usage:
    from precision_policy import PrecisionPolicy, use_fp8_transition

    policy = PrecisionPolicy(use_fp8_transition=True, default_dtype=torch.bfloat16)
    with policy.transition_fp8_context():
        y = linear_fp8(x, weight)   # casts internally to FP8

The policy is a module-level singleton; `get_precision_policy()` / `set_precision_policy()`
are the preferred accessors for the openfoldkernels patching path.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Optional

import torch


# ── Global policy singleton ──────────────────────────────────────────────────
_policy: Optional[PrecisionPolicy] = None


def get_precision_policy() -> PrecisionPolicy:
    """Return the current precision policy (lazily creates a default)."""
    global _policy
    if _policy is None:
        _policy = PrecisionPolicy()
    return _policy


def set_precision_policy(policy: PrecisionPolicy) -> None:
    """Replace the current precision policy."""
    global _policy
    _policy = policy


# ── Safe FP8 type lookup ─────────────────────────────────────────────────────
def _fp8_dtype() -> Optional[torch.dtype]:
    """Return the preferred FP8 type for GEMM inputs, or None if unsupported."""
    for candidate in (getattr(torch, "float8_e4m3fn", None),
                       getattr(torch, "float8_e4m3fnuz", None),
                       getattr(torch, "float8_e5m2", None),
                       getattr(torch, "float8_e5m2fnuz", None)):
        if candidate is not None:
            return candidate
    return None


_FP8_DTYPE = _fp8_dtype()
_FP8_AVAILABLE = _FP8_DTYPE is not None


# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class PrecisionPolicy:
    """Exclusion-first precision policy for Pairformer inference.

    Attributes:
        use_fp8_transition: If True, allow FP8 inside transition GEMMs.
        fp8_dtype: The FP8 data type for GEMM inputs (default: e4m3fn).
        default_dtype: Default compute dtype for everything else.
        accumulate_dtype: Accumulation dtype inside FP8 GEMMs (fp32 or bf16).
        tmu_dtype: Explicit dtype for TMU path (must NOT be FP8).
        attention_dtype: Explicit dtype for attention logits / softmax.
    """

    use_fp8_transition: bool = False
    fp8_dtype: Optional[torch.dtype] = field(default_factory=lambda: _FP8_DTYPE)
    default_dtype: torch.dtype = torch.bfloat16
    accumulate_dtype: torch.dtype = torch.float32
    tmu_dtype: Optional[torch.dtype] = None       # None → use default_dtype
    attention_dtype: Optional[torch.dtype] = None  # None → use default_dtype

    # ── FP8 calibration cache ────────────────────────────────────────────────
    # Maps id(weight) → float (scale = 1/amax).  Populated by calibrate_weights().
    _fp8_scales: dict = field(default_factory=dict)

    # ── guards ───────────────────────────────────────────────────────────────

    @property
    def fp8_available(self) -> bool:
        return _FP8_AVAILABLE and self.fp8_dtype is not None

    @property
    def fp8_enabled(self) -> bool:
        return self.use_fp8_transition and self.fp8_available

    @property
    def effective_tmu_dtype(self) -> torch.dtype:
        return self.tmu_dtype or self.default_dtype

    @property
    def effective_attention_dtype(self) -> torch.dtype:
        return self.attention_dtype or self.default_dtype

    # ── context managers ─────────────────────────────────────────────────────

    def calibrate_weight(self, weight: torch.Tensor) -> float:
        """Compute and cache the FP8 scale factor for a weight tensor.

        Uses static max-abs calibration: scale = fp8_max / max(|weight|).
        The scale is cached by id(weight) for O(1) lookup during inference.
        Must be called after checkpoint load, before first forward pass.
        """
        wid = id(weight)
        if wid in self._fp8_scales:
            return self._fp8_scales[wid]
        fp8_max = torch.finfo(self.fp8_dtype).max if self.fp8_dtype else 448.0
        amax = weight.detach().abs().max().item()
        scale = fp8_max / max(amax, 1e-12)
        self._fp8_scales[wid] = scale
        return scale

    def calibrate_module(self, module: torch.nn.Module) -> int:
        """Calibrate all Linear layers in a module tree. Returns count."""
        count = 0
        for m in module.modules():
            if isinstance(m, torch.nn.Linear):
                self.calibrate_weight(m.weight)
                count += 1
        return count

    @contextlib.contextmanager
    def transition_fp8_context(self):
        """Context manager that wraps a transition GEMM with FP8 casting.

        Usage inside a transition module::

            with policy.transition_fp8_context():
                x = _linear_fp8(x, weight, bias, accumulate_dtype=policy.accumulate_dtype)

        The context does NOT change global autocast state; it is a no-op if
        FP8 transitions are disabled.  Callers should still use it so the
        policy can inject scaling / amax tracking later if needed.
        """
        if not self.fp8_enabled:
            yield
            return
        # Future: insert FP8 scaling / amax calibration here.
        yield

    # ── validation ───────────────────────────────────────────────────────────

    def validate(self) -> list[str]:
        """Return a list of warnings if the policy looks unsafe."""
        warnings: list[str] = []
        if self.use_fp8_transition and not self.fp8_available:
            warnings.append(
                "FP8 transitions requested but no FP8 dtype is available "
                f"(PyTorch {torch.__version__}, CUDA cap {torch.cuda.get_device_capability()})"
            )
        if self.tmu_dtype is not None and str(self.tmu_dtype).startswith("float8"):
            warnings.append(
                f"TMU dtype is {self.tmu_dtype} — TMU gating and combine "
                "are highly sensitive to precision; FP8 is strongly discouraged."
            )
        if self.attention_dtype is not None and str(self.attention_dtype).startswith("float8"):
            warnings.append(
                f"Attention dtype is {self.attention_dtype} — softmax logits "
                "are highly sensitive to precision; FP8 is strongly discouraged."
            )
        return warnings


# ── low-level FP8 linear helper ──────────────────────────────────────────────

def _linear_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    accumulate_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """FP8 linear forward: cast x, weight to fp8 → gemm → cast output back.

    Args:
        x: [*, in_features] in default_dtype (bf16/fp16).
        weight: [out_features, in_features] in default_dtype.
        bias: Optional [out_features] in default_dtype.
        accumulate_dtype: Intermediate accumulation dtype (fp32 recommended).

    Returns:
        [*, out_features] in x.dtype.
    """
    policy = get_precision_policy()
    fp8_dt = policy.fp8_dtype or _FP8_DTYPE
    if fp8_dt is None:
        raise RuntimeError("FP8 dtype is not available on this platform.")

    orig_dtype = x.dtype

    # ── Static weight scaling ────────────────────────────────────────────
    # Without pre-scaling, values > fp8_max overflow to ∞ → NaN propagation.
    # We pre-scale both activation and weight before casting to FP8.
    fp8_max = torch.finfo(fp8_dt).max

    # Weight: static pre-calibrated scale (computed once after checkpoint load).
    scale_w = policy._fp8_scales.get(id(weight), 1.0)
    w_scaled = weight / scale_w if scale_w != 1.0 else weight
    w_fp8 = w_scaled.to(fp8_dt)

    # Activation: dynamic amax (one reduction, negligible vs GEMM cost).
    # LayerNorm ensures μ≈0, but SiLU/ReLU can produce large values.
    x_amax = x.detach().abs().max()
    scale_x = max(float(x_amax) / fp8_max, 1.0)  # scale ≥ 1, so x/scale fits in FP8
    x_scaled = x / scale_x
    x_fp8 = x_scaled.to(fp8_dt)

    # cuBLAS FP8 GEMM: PyTorch dispatches via torch._scaled_mm or fallback.
    # On SM90+ with PyTorch ≥ 2.10 torch._scaled_mm is the preferred path.
    _scaled_mm = getattr(torch.ops.aten, "_scaled_mm", None)
    if _scaled_mm is not None and x_fp8.is_cuda:
        # _scaled_mm(a, b, scale_a, scale_b, bias=None, out_dtype, ...)
        # Computes: (a.to(out_dtype) * scale_a) @ (b.to(out_dtype) * scale_b)
        # With pre-scaled inputs: x_fp8 = x / scale_x, w_fp8 = weight / scale_w
        #   → (x_fp8 * scale_x) @ (w_fp8 * scale_w) = x @ weight (recovered)
        scale_a = torch.full([], scale_x, device=x.device, dtype=torch.float32)
        scale_b = torch.full([], scale_w, device=x.device, dtype=torch.float32)
        # Reshape to 2D
        *leading, k = x.shape
        x_2d = x_fp8.reshape(-1, k)
        out_2d = _scaled_mm(
            x_2d, w_fp8.t(),
            scale_a, scale_b,
            bias=None,          # bias handled after cast-back
            out_dtype=accumulate_dtype,
        )
        y = out_2d.reshape(*leading, -1)
    else:
        # Fallback: upcast to accumulate_dtype, do standard matmul.
        x_up = x_fp8.to(accumulate_dtype)
        w_up = w_fp8.to(accumulate_dtype)
        y = torch.nn.functional.linear(x_up, w_up)
        y = y.to(accumulate_dtype)

    y = y.to(orig_dtype)
    if bias is not None:
        y = y + bias.to(device=y.device, dtype=orig_dtype)
    return y
