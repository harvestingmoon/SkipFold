"""Cute/FA4 attention with additive bias.

This is a low-level port of the Triton bias-attention utility in
attention_pair_bias_triton.py. It keeps the same external calling pattern:

    out = attention_with_bias(q, k, v, bias=None, causal=False, softmax_scale=None)

Inputs use BSHD layout:
  q:    [B, Sq, H, D]
  k/v:  [B, Sk, H, D]
  bias: broadcastable to [B, H, Sq, Sk] or [B, H, 1, Sk]

Implementation notes:
  - Forward and dQ/dK/dV use flash_attn.cute score_mod / score_mod_bwd.
  - Matrix-form dBias uses a small custom Cute kernel.
  - Vector-form dBias is reduced through a dense torch fallback because FA4's
    score_mod backward path does not expose aux-tensor gradients directly.
"""

from __future__ import annotations

import math

import torch

try:
    import cutlass
    import cutlass.cute as cute
    import cuda.bindings.driver as cuda_driver
    from cutlass.cute.runtime import from_dlpack
    from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd

    _CUTE_FLASH_BIAS_AVAILABLE = (
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9
    )
except Exception:
    cutlass = None
    cute = None
    cuda_driver = None
    from_dlpack = None
    _flash_attn_fwd = None
    _flash_attn_bwd = None
    _CUTE_FLASH_BIAS_AVAILABLE = False


_LOG2_E = 1.4426950408889634
_DBIAS_THREADS = 128
_DBIAS_WARPS = _DBIAS_THREADS // 32
_DBIAS_COMPILED_CACHE = {}


def _require_cute_available() -> None:
    if not _CUTE_FLASH_BIAS_AVAILABLE:
        raise RuntimeError(
            "Cute flash-attention with bias requires flash_attn.cute, cutlass.cute, "
            "CUDA, and SM90+ hardware"
        )


def _contiguous_last_dim(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _prepare_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tuple(_contiguous_last_dim(tensor) for tensor in (q, k, v))


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[int, int, int, int]:
    _require_cute_available()

    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("q, k, v must all be rank-4 tensors in BSHD layout")

    batch, seqlen_q, nheads, head_dim = q.shape
    batch_k, seqlen_k, nheads_k, head_dim_k = k.shape
    batch_v, seqlen_v, nheads_v, head_dim_v = v.shape
    if (batch_k, seqlen_v, nheads_k, head_dim_k) != (batch, seqlen_k, nheads, head_dim):
        raise ValueError("k must have shape [B, Sk, H, D] matching q except sequence length")
    if (batch_v, seqlen_v, nheads_v, head_dim_v) != (batch, seqlen_k, nheads, head_dim):
        raise ValueError("v must have shape [B, Sk, H, D] matching k")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Cute flash attention with bias only supports fp16 and bf16 inputs")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q, k, v must share the same dtype")
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("q, k, v must be CUDA tensors")
    if head_dim < 8 or head_dim > 256 or head_dim % 8 != 0:
        raise ValueError("head_dim must be in [8, 256] and divisible by 8 for Cute flash attention")

    if bias is not None:
        if bias.dim() != 4:
            raise ValueError("bias must be rank-4 and broadcastable to [B, H, Sq, Sk]")
        if bias.dtype not in (q.dtype, torch.float32):
            raise ValueError("bias dtype must match q dtype or be float32")
        if not bias.is_cuda:
            raise ValueError("bias must be a CUDA tensor")
        if bias.shape[-1] != seqlen_k:
            raise ValueError("bias last dimension must equal key sequence length")

    return batch, seqlen_q, seqlen_k, nheads


def _normalize_bias(
    bias: torch.Tensor | None,
    batch: int,
    seqlen_q: int,
    seqlen_k: int,
    nheads: int,
) -> tuple[torch.Tensor | None, str, tuple[int, ...] | None]:
    if bias is None:
        return None, "none", None

    original_shape = tuple(bias.shape)
    bias = _contiguous_last_dim(bias)

    if bias.shape[2] == 1:
        target_shape = (batch, nheads, 1, seqlen_k)
        bias_type = "vector"
    elif bias.shape[2] == seqlen_q:
        target_shape = (batch, nheads, seqlen_q, seqlen_k)
        bias_type = "matrix"
    else:
        raise RuntimeError(
            "Last 2 dimensions of bias must be (1, seqlen_k) or (seqlen_q, seqlen_k)"
        )

    try:
        bias = bias.expand(target_shape).contiguous()
    except RuntimeError as exc:
        raise RuntimeError(
            f"bias shape {tuple(original_shape)} is not broadcastable to {target_shape}"
        ) from exc

    return bias, bias_type, original_shape


def _reduce_expanded_bias_grad(dbias: torch.Tensor, original_shape: tuple[int, ...]) -> torch.Tensor:
    if tuple(dbias.shape) == original_shape:
        return dbias
    for dim, (expanded, original) in enumerate(zip(dbias.shape, original_shape)):
        if original == 1 and expanded != 1:
            dbias = dbias.sum(dim=dim, keepdim=True)
    return dbias.reshape(original_shape)


def _resolve_softmax_scale(head_dim: int, softmax_scale: float | None) -> float:
    return softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(head_dim)


def _score_mod_config(
    bias_type: str,
    bias_expanded: torch.Tensor | None,
) -> tuple[object | None, object | None, list[torch.Tensor] | None]:
    if bias_type == "matrix":
        return _bias_score_mod_matrix, _bias_score_mod_bwd_identity, [bias_expanded]
    if bias_type == "vector":
        return _bias_score_mod_vector, _bias_score_mod_bwd_identity, [bias_expanded]
    return None, None, None


def _compute_delta(out: torch.Tensor, do: torch.Tensor) -> torch.Tensor:
    return (out.float() * do.float()).sum(dim=-1).permute(0, 2, 1).contiguous()


if _CUTE_FLASH_BIAS_AVAILABLE:
    @cute.jit
    def _bias_score_mod_matrix(score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        bias = aux_tensors[0]

        b = b_idx[0]
        h = h_idx[0]
        q = q_idx[0]
        n_vals = cutlass.const_expr(cute.size(score.shape))

        bias_vec = cute.make_rmem_tensor(score.shape, bias.element_type)
        for i in cutlass.range_constexpr(n_vals):
            bias_vec[i] = bias[b, h, q, kv_idx[i]]
        return score + bias_vec.load().to(cutlass.Float32)


    _bias_score_mod_matrix.__vec_size__ = 1

    @cute.jit
    def _bias_score_mod_vector(score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        bias = aux_tensors[0]

        b = b_idx[0]
        h = h_idx[0]
        n_vals = cutlass.const_expr(cute.size(score.shape))

        bias_vec = cute.make_rmem_tensor(score.shape, bias.element_type)
        for i in cutlass.range_constexpr(n_vals):
            bias_vec[i] = bias[b, h, 0, kv_idx[i]]
        return score + bias_vec.load().to(cutlass.Float32)


    _bias_score_mod_vector.__vec_size__ = 1

    @cute.jit
    def _bias_score_mod_bwd_identity(grad, score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        return grad


    @cute.kernel
    def _matrix_bias_grad_kernel(
        g_q: cute.Tensor,
        g_k: cute.Tensor,
        g_v: cute.Tensor,
        g_do: cute.Tensor,
        g_bias: cute.Tensor,
        g_lse: cute.Tensor,
        g_delta: cute.Tensor,
        g_db: cute.Tensor,
        softmax_scale: cutlass.Float32,
        causal: cutlass.Constexpr[bool] = False,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        q_tile_idx, bh_idx, _ = cute.arch.block_idx()

        lane = tidx % cute.arch.WARP_SIZE
        warp_idx = tidx // cute.arch.WARP_SIZE
        q_idx = q_tile_idx * _DBIAS_WARPS + warp_idx

        seqlen_q = cutlass.const_expr(cute.size(g_q.shape[1]))
        seqlen_k = cutlass.const_expr(cute.size(g_k.shape[1]))
        num_heads = cutlass.const_expr(cute.size(g_q.shape[2]))
        head_dim = cutlass.const_expr(cute.size(g_q.shape[3]))
        batch_idx = bh_idx // num_heads
        head_idx = bh_idx - batch_idx * num_heads

        smem = cutlass.utils.SmemAllocator()
        s_q = smem.allocate_tensor(
            g_q.element_type,
            cute.make_layout((_DBIAS_WARPS, head_dim)),
            byte_alignment=16,
        )
        s_do = smem.allocate_tensor(
            g_do.element_type,
            cute.make_layout((_DBIAS_WARPS, head_dim)),
            byte_alignment=16,
        )

        loads_per_lane = cutlass.const_expr((head_dim + cute.arch.WARP_SIZE - 1) // cute.arch.WARP_SIZE)
        for load_idx in cutlass.range_constexpr(loads_per_lane):
            d_idx = lane + load_idx * cute.arch.WARP_SIZE
            if q_idx < seqlen_q and d_idx < head_dim:
                s_q[warp_idx, d_idx] = g_q[batch_idx, q_idx, head_idx, d_idx]
                s_do[warp_idx, d_idx] = g_do[batch_idx, q_idx, head_idx, d_idx]
        cute.arch.sync_threads()

        if q_idx < seqlen_q:
            lse_row = cutlass.Float32(g_lse[batch_idx, head_idx, q_idx])
            delta_row = cutlass.Float32(g_delta[batch_idx, head_idx, q_idx])

            for k_base in cutlass.range(0, seqlen_k, cute.arch.WARP_SIZE):
                k_idx = k_base + lane
                if k_idx < seqlen_k:
                    if cutlass.const_expr(causal) and q_idx < k_idx:
                        g_db[batch_idx, head_idx, q_idx, k_idx] = g_db.element_type(0)
                    else:
                        qk = cutlass.Float32(0.0)
                        dp = cutlass.Float32(0.0)
                        for d_idx in cutlass.range_constexpr(head_dim):
                            qk += cutlass.Float32(s_q[warp_idx, d_idx]) * cutlass.Float32(
                                g_k[batch_idx, k_idx, head_idx, d_idx]
                            )
                            dp += cutlass.Float32(s_do[warp_idx, d_idx]) * cutlass.Float32(
                                g_v[batch_idx, k_idx, head_idx, d_idx]
                            )

                        score = qk * softmax_scale + cutlass.Float32(
                            g_bias[batch_idx, head_idx, q_idx, k_idx]
                        )
                        prob = cute.math.exp2((score - lse_row) * cutlass.Float32(_LOG2_E), fastmath=True)
                        g_db[batch_idx, head_idx, q_idx, k_idx] = g_db.element_type(
                            prob * (dp - delta_row)
                        )


    @cute.jit
    def _launch_matrix_bias_grad_kernel(
        g_q,
        g_k,
        g_v,
        g_do,
        g_bias,
        g_lse,
        g_delta,
        g_db,
        softmax_scale,
        stream,
        causal: cutlass.Constexpr[bool] = False,
    ):
        seqlen_q = cute.size(g_q.shape[1])
        batch_size = cute.size(g_q.shape[0])
        num_heads = cute.size(g_q.shape[2])
        _matrix_bias_grad_kernel(
            g_q,
            g_k,
            g_v,
            g_do,
            g_bias,
            g_lse,
            g_delta,
            g_db,
            softmax_scale,
            causal=causal,
        ).launch(
            grid=[(seqlen_q + _DBIAS_WARPS - 1) // _DBIAS_WARPS, batch_size * num_heads, 1],
            block=[_DBIAS_THREADS, 1, 1],
            stream=stream,
        )


def _get_compiled_matrix_bias_grad(
    g_q,
    g_k,
    g_v,
    g_do,
    g_bias,
    g_lse,
    g_delta,
    g_db,
    softmax_scale: float,
    stream,
    causal: bool,
):
    cache_key = (
        tuple(g_q.shape),
        tuple(g_k.shape),
        tuple(g_bias.shape),
        g_q.element_type,
        g_bias.element_type,
        bool(causal),
        float(softmax_scale),
    )
    compiled = _DBIAS_COMPILED_CACHE.get(cache_key)
    if compiled is None:
        compiled = cute.compile(
            _launch_matrix_bias_grad_kernel,
            g_q,
            g_k,
            g_v,
            g_do,
            g_bias,
            g_lse,
            g_delta,
            g_db,
            cutlass.Float32(softmax_scale),
            stream,
            causal=causal,
        )
        _DBIAS_COMPILED_CACHE[cache_key] = compiled
    return compiled


def _compute_bias_grad_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    bias: torch.Tensor,
    bias_type: str,
    causal: bool,
    softmax_scale: float,
) -> torch.Tensor:
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * softmax_scale
    scores = scores + bias.float()
    if causal:
        causal_mask = torch.ones(
            scores.shape[-2],
            scores.shape[-1],
            device=scores.device,
            dtype=torch.bool,
        ).tril()
        scores = scores.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

    probs = torch.exp(scores - lse.float().unsqueeze(-1))
    dp = torch.einsum("bqhd,bkhd->bhqk", do.float(), v.float())
    delta = _compute_delta(out, do).unsqueeze(-1)
    dbias = probs * (dp - delta)
    if bias_type == "vector":
        dbias = dbias.sum(dim=2, keepdim=True)
    return dbias.to(bias.dtype)


def _compute_matrix_bias_grad_cute(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    bias: torch.Tensor,
    causal: bool,
    softmax_scale: float,
) -> torch.Tensor:
    dbias = torch.empty_like(bias)
    delta = _compute_delta(out, do)
    lse = lse.contiguous()

    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    g_q = from_dlpack(q)
    g_k = from_dlpack(k)
    g_v = from_dlpack(v)
    g_do = from_dlpack(do)
    g_bias = from_dlpack(bias)
    g_lse = from_dlpack(lse)
    g_delta = from_dlpack(delta)
    g_db = from_dlpack(dbias)

    compiled = _get_compiled_matrix_bias_grad(
        g_q,
        g_k,
        g_v,
        g_do,
        g_bias,
        g_lse,
        g_delta,
        g_db,
        softmax_scale,
        stream,
        causal,
    )
    compiled(
        g_q,
        g_k,
        g_v,
        g_do,
        g_bias,
        g_lse,
        g_delta,
        g_db,
        cutlass.Float32(softmax_scale),
        stream,
    )
    return dbias


def _flash_attn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor | None = None,
    causal: bool = False,
    softmax_scale: float | None = None,
):
    q, k, v = _prepare_qkv(q, k, v)
    batch, seqlen_q, seqlen_k, nheads = _validate_inputs(q, k, v, bias)
    bias_expanded, bias_type, _ = _normalize_bias(bias, batch, seqlen_q, seqlen_k, nheads)
    softmax_scale = _resolve_softmax_scale(q.shape[-1], softmax_scale)
    score_mod, _, aux_tensors = _score_mod_config(bias_type, bias_expanded)

    out, lse = _flash_attn_fwd(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        return_lse=True,
        score_mod=score_mod,
        aux_tensors=aux_tensors,
    )
    return out, lse, softmax_scale


def _flash_attn_backward(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    db: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    causal: bool = False,
    softmax_scale: float | None = None,
):
    q, k, v = _prepare_qkv(q, k, v)
    do = _contiguous_last_dim(do)
    batch, seqlen_q, seqlen_k, nheads = _validate_inputs(q, k, v, bias)
    bias_expanded, bias_type, original_bias_shape = _normalize_bias(
        bias, batch, seqlen_q, seqlen_k, nheads
    )
    softmax_scale = _resolve_softmax_scale(q.shape[-1], softmax_scale)
    score_mod, score_mod_bwd, aux_tensors = _score_mod_config(bias_type, bias_expanded)

    _flash_attn_bwd(
        q=q,
        k=k,
        v=v,
        out=o,
        dout=do,
        lse=lse,
        softmax_scale=softmax_scale,
        causal=causal,
        dq=dq,
        dk=dk,
        dv=dv,
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        aux_tensors=aux_tensors,
    )

    if db is None or bias_expanded is None or original_bias_shape is None:
        return

    if bias_type == "matrix":
        try:
            db_expanded = _compute_matrix_bias_grad_cute(
                q=q,
                k=k,
                v=v,
                do=do,
                out=o,
                lse=lse,
                bias=bias_expanded,
                causal=causal,
                softmax_scale=softmax_scale,
            )
        except Exception:
            db_expanded = _compute_bias_grad_torch(
                q=q,
                k=k,
                v=v,
                do=do,
                out=o,
                lse=lse,
                bias=bias_expanded,
                bias_type=bias_type,
                causal=causal,
                softmax_scale=softmax_scale,
            )
    else:
        db_expanded = _compute_bias_grad_torch(
            q=q,
            k=k,
            v=v,
            do=do,
            out=o,
            lse=lse,
            bias=bias_expanded,
            bias_type=bias_type,
            causal=causal,
            softmax_scale=softmax_scale,
        )

    db.copy_(_reduce_expanded_bias_grad(db_expanded, original_bias_shape))


class FlashAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bias=None, causal=False, softmax_scale=None):
        q, k, v = _prepare_qkv(q, k, v)
        out, lse, ctx.softmax_scale = _flash_attn_forward(
            q=q,
            k=k,
            v=v,
            bias=bias,
            causal=causal,
            softmax_scale=softmax_scale,
        )
        ctx.causal = causal
        ctx.has_bias = bias is not None
        ctx.save_for_backward(q, k, v, out, lse, bias if bias is not None else q.new_empty(0))
        return out

    @staticmethod
    def backward(ctx, do):
        q, k, v, out, lse, saved_bias = ctx.saved_tensors
        bias = saved_bias if ctx.has_bias else None
        with torch.inference_mode():
            dq = torch.empty_like(q)
            dk = torch.empty_like(k)
            dv = torch.empty_like(v)
            db = torch.empty_like(bias) if bias is not None else None
            _flash_attn_backward(
                do=do,
                q=q,
                k=k,
                v=v,
                o=out,
                lse=lse,
                dq=dq,
                dk=dk,
                dv=dv,
                db=db,
                bias=bias,
                causal=ctx.causal,
                softmax_scale=ctx.softmax_scale,
            )
        return dq, dk, dv, db, None, None


def attention_with_bias(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor | None = None,
    causal: bool = False,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    return FlashAttnFunc.apply(q, k, v, bias, causal, softmax_scale)


__all__ = [
    "FlashAttnFunc",
    "attention_with_bias",
    "_CUTE_FLASH_BIAS_AVAILABLE",
    "_flash_attn_forward",
    "_flash_attn_backward",
]