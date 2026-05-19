"""Triangle attention with an FA4/CuteDSL fast path.

The fast path delegates the attention core to attention_with_bias_cute and
materializes the learned triangle bias as a vector bias of shape [B*I, H, 1, J].
When FA4 is unavailable or an incompatible execution mode is requested, the
module falls back to the standard OpenFold attention path.
"""

import math
from functools import partial, partialmethod

import torch
import torch.nn as nn
import torch.nn.functional as F

import openfold3.core.config.default_linear_init_config as lin_init
from openfold3.core.model.primitives import Attention, LayerNorm, Linear
from openfold3.core.utils.chunk_utils import chunk_layer
from openfold3.core.utils.tensor_utils import permute_final_dims
from attention_with_bias_cute import (
    _CUTE_FLASH_BIAS_AVAILABLE,
    attention_with_bias,
)

_FA4_AVAILABLE = _CUTE_FLASH_BIAS_AVAILABLE


def _fa4_dtype_ok(dtype: torch.dtype, c_hidden: int) -> bool:
    return dtype in (torch.float16, torch.bfloat16) and c_hidden <= 256 and c_hidden % 8 == 0


@torch.compiler.disable
def _tensor_cache_key(tensor: torch.Tensor | None):
    if tensor is None:
        return None
    try:
        version = tensor._version
    except RuntimeError:
        version = 0
    return (
        tensor.data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
        version,
    )


class TriangleAttentionCute(nn.Module):
    """OpenFold3 TriangleAttention with an FA4-backed forward path."""

    def __init__(
        self,
        c_in,
        c_hidden,
        no_heads,
        starting=True,
        inf=1e9,
        linear_init_params=lin_init.tri_att_init,
        use_fa4: bool = True,
        score_mod_vec_nomask: int = 2,
        score_mod_vec_mask: int = 1,
        use_contiguous_k_score_mod: bool = True,
        enable_inference_mask_cache: bool = True,
        use_fused_qkv: bool = False,
    ):
        super().__init__()

        self.c_in = c_in
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.starting = starting
        self.inf = inf
        self.use_fa4 = use_fa4 and _FA4_AVAILABLE
        self.enable_inference_mask_cache = enable_inference_mask_cache
        self.use_fused_qkv = use_fused_qkv

        # Accepted for backward compatibility with the previous score_mod path.
        _ = score_mod_vec_nomask, score_mod_vec_mask, use_contiguous_k_score_mod

        self.layer_norm = LayerNorm(self.c_in)
        self.linear_z = Linear(c_in, self.no_heads, **linear_init_params.linear_z)
        self.mha = Attention(
            c_q=self.c_in,
            c_k=self.c_in,
            c_v=self.c_in,
            c_hidden=self.c_hidden,
            no_heads=self.no_heads,
            linear_init_params=linear_init_params.mha,
        )

        self._cached_mask_bias_key = None
        self._cached_mask_bias = None
        self._cached_fused_qkv_key = None
        self._cached_fused_qkv_weight = None
        self._cached_fused_qkv_bias = None

    def clear_inference_cache(self) -> None:
        self._cached_mask_bias_key = None
        self._cached_mask_bias = None
        self._cached_fused_qkv_key = None
        self._cached_fused_qkv_weight = None
        self._cached_fused_qkv_bias = None

    def _cache_enabled(self) -> bool:
        return self.enable_inference_mask_cache and not torch.is_grad_enabled()

    def _fused_qkv_cache_enabled(self) -> bool:
        return self.use_fused_qkv and not torch.is_grad_enabled()

    def _pack_fused_qkv_params(self, dtype: torch.dtype, device: torch.device):
        linear_q = self.mha.linear_q
        linear_k = self.mha.linear_k
        linear_v = self.mha.linear_v

        weight = torch.cat(
            [linear_q.weight, linear_k.weight, linear_v.weight],
            dim=0,
        ).to(device=device, dtype=dtype).contiguous()

        if linear_q.bias is None and linear_k.bias is None and linear_v.bias is None:
            bias = None
        else:
            bias_chunks = []
            for linear in (linear_q, linear_k, linear_v):
                if linear.bias is None:
                    bias_chunks.append(
                        torch.zeros(
                            linear.weight.shape[0],
                            device=linear.weight.device,
                            dtype=linear.weight.dtype,
                        )
                    )
                else:
                    bias_chunks.append(linear.bias)
            bias = torch.cat(bias_chunks, dim=0).to(device=device, dtype=dtype).contiguous()

        return weight, bias

    def _get_fused_qkv_params(self, x_flat: torch.Tensor):
        if not self.use_fused_qkv:
            return None, None

        if not self._fused_qkv_cache_enabled():
            return self._pack_fused_qkv_params(x_flat.dtype, x_flat.device)

        linear_q = self.mha.linear_q
        linear_k = self.mha.linear_k
        linear_v = self.mha.linear_v
        key = (
            _tensor_cache_key(linear_q.weight),
            _tensor_cache_key(linear_k.weight),
            _tensor_cache_key(linear_v.weight),
            _tensor_cache_key(linear_q.bias),
            _tensor_cache_key(linear_k.bias),
            _tensor_cache_key(linear_v.bias),
            x_flat.dtype,
            x_flat.device,
        )
        if key != self._cached_fused_qkv_key:
            weight, bias = self._pack_fused_qkv_params(x_flat.dtype, x_flat.device)
            self._cached_fused_qkv_weight = weight
            self._cached_fused_qkv_bias = bias
            self._cached_fused_qkv_key = key

        return self._cached_fused_qkv_weight, self._cached_fused_qkv_bias

    def _get_mask_bias(
        self,
        mask_flat: torch.Tensor,
        batch: int,
        i_dim: int,
        j_dim: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if not self._cache_enabled():
            return (self.inf * (mask_flat - 1)).reshape(batch * i_dim, 1, 1, j_dim).to(dtype).contiguous()

        key = (
            _tensor_cache_key(mask_flat),
            batch,
            i_dim,
            j_dim,
            dtype,
            self.inf,
        )
        if key != self._cached_mask_bias_key or self._cached_mask_bias is None:
            self._cached_mask_bias = (
                (self.inf * (mask_flat - 1)).reshape(batch * i_dim, 1, 1, j_dim).to(dtype).contiguous()
            )
            self._cached_mask_bias_key = key
        return self._cached_mask_bias

    @torch.no_grad()
    def load_from_of3(self, ref: nn.Module) -> None:
        self.load_state_dict(ref.state_dict())

    @torch.jit.ignore
    def _chunk(
        self,
        x: torch.Tensor,
        biases: list[torch.Tensor],
        chunk_size: int,
        use_deepspeed_evo_attention: bool = False,
        use_cueq_triangle_kernels: bool = False,
        use_lma: bool = False,
        inplace_safe: bool = False,
    ) -> torch.Tensor:
        mha_inputs = {
            "q_x": x,
            "kv_x": x,
            "biases": biases,
        }

        return chunk_layer(
            partial(
                self.mha,
                use_deepspeed_evo_attention=use_deepspeed_evo_attention,
                use_cueq_triangle_kernels=use_cueq_triangle_kernels,
                use_lma=use_lma,
            ),
            mha_inputs,
            chunk_size=chunk_size,
            no_batch_dims=len(x.shape[:-2]),
            _out=x if inplace_safe else None,
        )

    def _forward_fa4(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        *batch_dims, i_dim, j_dim, c_dim = x.shape
        batch = math.prod(batch_dims) if batch_dims else 1

        x_flat = self.layer_norm(x).reshape(batch, i_dim, j_dim, c_dim)
        mask_flat = mask.reshape(batch, i_dim, j_dim)

        triangle_bias = self.linear_z(x_flat)
        triangle_bias = triangle_bias.permute(0, 1, 3, 2).reshape(
            batch * i_dim, self.no_heads, 1, j_dim
        ).contiguous()
        triangle_bias = triangle_bias.to(x_flat.dtype)

        mask_bias = self._get_mask_bias(mask_flat, batch, i_dim, j_dim, x_flat.dtype)
        bias = triangle_bias + mask_bias

        def _reshape_qkv(tensor: torch.Tensor) -> torch.Tensor:
            tensor = tensor.view(batch, i_dim, j_dim, self.no_heads, self.c_hidden)
            return tensor.reshape(batch * i_dim, j_dim, self.no_heads, self.c_hidden).contiguous()

        if self.use_fused_qkv:
            fused_weight, fused_bias = self._get_fused_qkv_params(x_flat)
            qkv = F.linear(x_flat, fused_weight, fused_bias)
            qkv = qkv.view(batch, i_dim, j_dim, 3, self.no_heads, self.c_hidden)
            q = qkv[..., 0, :, :].reshape(batch * i_dim, j_dim, self.no_heads, self.c_hidden).contiguous()
            k = qkv[..., 1, :, :].reshape(batch * i_dim, j_dim, self.no_heads, self.c_hidden).contiguous()
            v = qkv[..., 2, :, :].reshape(batch * i_dim, j_dim, self.no_heads, self.c_hidden).contiguous()
        else:
            q = _reshape_qkv(self.mha.linear_q(x_flat))
            k = _reshape_qkv(self.mha.linear_k(x_flat))
            v = _reshape_qkv(self.mha.linear_v(x_flat))

        out = attention_with_bias(
            q,
            k,
            v,
            bias=bias,
            causal=False,
            softmax_scale=1.0 / math.sqrt(self.c_hidden),
        )

        out = out.view(batch, i_dim, j_dim, self.no_heads, self.c_hidden)
        out = out.reshape(batch, i_dim, j_dim, self.no_heads * self.c_hidden)

        if self.mha.linear_g is not None:
            gate = torch.sigmoid(self.mha.linear_g(x_flat))
            out = out * gate
        out = self.mha.linear_o(out)
        return out.reshape(*batch_dims, i_dim, j_dim, c_dim)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        chunk_size: int | None = None,
        use_deepspeed_evo_attention: bool = False,
        use_cueq_triangle_kernels: bool = False,
        use_lma: bool = False,
        inplace_safe: bool = False,
    ) -> torch.Tensor:
        if mask is None:
            mask = x.new_ones(x.shape[:-1])

        if not self.starting:
            x = x.transpose(-2, -3)
            mask = mask.transpose(-1, -2)

        try_fa4 = (
            self.use_fa4
            and chunk_size is None
            and not use_deepspeed_evo_attention
            and not use_cueq_triangle_kernels
            and not use_lma
            and _fa4_dtype_ok(x.dtype, self.c_hidden)
        )
        if try_fa4:
            x = self._forward_fa4(x, mask)
        else:
            x = self.layer_norm(x)
            mask_bias = (self.inf * (mask - 1))[..., :, None, None, :]
            triangle_bias = permute_final_dims(self.linear_z(x), (2, 0, 1)).unsqueeze(-4)
            biases = [mask_bias, triangle_bias]

            if chunk_size is not None:
                x = self._chunk(
                    x,
                    biases,
                    chunk_size,
                    use_deepspeed_evo_attention=use_deepspeed_evo_attention,
                    use_cueq_triangle_kernels=use_cueq_triangle_kernels,
                    use_lma=use_lma,
                    inplace_safe=inplace_safe,
                )
            else:
                x = self.mha(
                    q_x=x,
                    kv_x=x,
                    biases=biases,
                    use_deepspeed_evo_attention=use_deepspeed_evo_attention,
                    use_cueq_triangle_kernels=use_cueq_triangle_kernels,
                    use_lma=use_lma,
                )

        if not self.starting:
            x = x.transpose(-2, -3)

        return x


TriangleAttentionCuteStartingNode = TriangleAttentionCute


class TriangleAttentionCuteEndingNode(TriangleAttentionCute):
    __init__ = partialmethod(TriangleAttentionCute.__init__, starting=False)
