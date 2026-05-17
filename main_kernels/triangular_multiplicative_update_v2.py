"""
triangular_multiplicative_update_v2.py

Optimized triangle multiplicative update for OpenFold3-style pair activations.

Design choices:
- Fuses A/B projection linears (linear_ab_p and linear_ab_g) to reduce kernel launches.
- Uses batched GEMM (torch.bmm) over flattened [batch * hidden] slices instead of
  generic einsum to improve throughput and reduce overhead.
- Supports an experimental prepacked-bmm path that writes projection output into
  combine-ready buffers (still pure PyTorch).
- Supports an experimental inference-only CuTeDSL GEMM backend for the cubic
	combine step, guarded behind an explicit opt-in flag.
- **Count-HODLR TMU** — Global CountSketch + exact dense diagonal splice for
  long sequences (N ≥ 512), achieving sub-cubic complexity with exact local
  interactions. Uses torch.bmm throughout for peak cuBLAS throughput.
- Preserves output math of TriangleMultiplicativeUpdate after weight loading.
"""

import math
import time
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from functools import partialmethod

import torch
import torch.nn as nn


def _resolve_tensorop_gemm():
	for module_name in (
		"main_kernels.tensorop_gemm",
		"main_kernels.tensorop_gemm",
		"main_kernels.tensorop_gemm",
	):
		try:
			return import_module(module_name).TensorOpGemm
		except Exception:
			continue

	module_path = Path(__file__).resolve().parent / "tensorop_gemm.py"
	if not module_path.is_file():
		return None

	try:
		spec = spec_from_file_location("_local_tensorop_gemm", module_path)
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
	_CUTE_TRI_MUL_AVAILABLE = TensorOpGemm is not None
except Exception:
	cutlass = None
	cute = None
	from_dlpack = None
	TensorOpGemm = None
	_CUTE_TRI_MUL_AVAILABLE = False

# ── cuEquivariance exact fused TMU (optional backend) ─────────────────────
try:
	import cuequivariance_torch as _cueq
	import cuequivariance_ops_torch as _cueq_ops  # compiled kernel library
	from cuequivariance_torch import triangle_multiplicative_update as _cueq_tmu
	_CUEQ_AVAILABLE = True
except ImportError:
	_cueq = None
	_cueq_ops = None
	_cueq_tmu = None
	_CUEQ_AVAILABLE = False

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
	# CuTeDSL dense GEMM expects A as [M, K, L] with batch in the last mode.
	mA = from_dlpack(a_bmm.permute(1, 2, 0), assumed_align=16)
	mA = mA.mark_layout_dynamic(leading_dim=1).mark_compact_shape_dynamic(
		mode=1,
		stride_order=(2, 0, 1),
		divisibility=(128 // cutlass_dtype.width),
	)
	mA.element_type = cutlass_dtype
	return mA


def _wrap_cutedsl_b(b_bmm: torch.Tensor, cutlass_dtype):
	# CuTeDSL dense GEMM expects B as [N, K, L] with the N-major layout.
	mB = from_dlpack(b_bmm.permute(2, 1, 0), assumed_align=16)
	mB = mB.mark_layout_dynamic(leading_dim=0).mark_compact_shape_dynamic(
		mode=0,
		stride_order=(2, 1, 0),
		divisibility=(128 // cutlass_dtype.width),
	)
	mB.element_type = cutlass_dtype
	return mB


def _wrap_cutedsl_c(c_bmm: torch.Tensor, cutlass_dtype):
	# Keep the output physically as [L, M, N] so we can reshape it back cheaply.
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



import openfold3.core.config.default_linear_init_config as lin_init
from openfold3.core.model.primitives import LayerNorm, Linear

class TriangularMultiplicativeUpdateV2(nn.Module):
	"""Optimized variant of AF2/AF3 triangle multiplicative update.

	The module can be initialized from either:
	- TriangleMultiplicativeUpdate (separate a/b projections)
	- FusedTriangleMultiplicativeUpdate (already fused projections)
	using `load_from_original`.
	 """

	def __init__(
		self,
		c_z: int,
		c_hidden: int,
		outgoing: bool = True,
		linear_init_params=lin_init.fused_tri_mul_init,
		use_bmm: bool = True,
		use_prepacked_bmm: bool = False,
		use_cutedsl_bmm: bool = False,
		# Count-HODLR parameters
		use_count_hodlr: bool = False,
		sketch_rank: int = 128,
		sketch_seed: int = 42,
		count_hodlr_block_size: int = 128,
		count_hodlr_min_tokens: int = 512,
		# Nyström parameters (spatial index sampling)
		use_nystrom: bool = False,
		sampling_divisor: int = 3,
		# SAD-HODLR parameters (shifted anchor-dilated)
		use_sad_hodlr: bool = False,
		sad_dilation: int = 4,
		sad_anchor_width: int = 16,
		layer_idx: int = -1,
		total_tmu_layers: int = 0,
		# cuEquivariance exact fused backend
		use_cueq: bool = False,
	):
		super().__init__()
		self.c_z = c_z
		self.c_hidden = c_hidden
		self.outgoing = outgoing
		self.use_bmm = use_bmm
		self.use_prepacked_bmm = use_prepacked_bmm
		self.use_cutedsl_bmm = use_cutedsl_bmm
		self.use_count_hodlr = use_count_hodlr
		self.use_nystrom = use_nystrom
		self.sketch_rank = sketch_rank
		self.sampling_divisor = sampling_divisor
		self.count_hodlr_block_size = count_hodlr_block_size
		self.count_hodlr_min_tokens = count_hodlr_min_tokens
		self.use_sad_hodlr = use_sad_hodlr
		self.sad_dilation = sad_dilation
		self.sad_anchor_width = sad_anchor_width
		self.layer_idx = layer_idx
		self.total_tmu_layers = total_tmu_layers
		self.use_cueq = use_cueq and _CUEQ_AVAILABLE
		self.last_combine_backend = "uninitialized"

		if self.use_prepacked_bmm and not self.use_bmm:
			raise ValueError("use_prepacked_bmm requires use_bmm=True")

		self.layer_norm_in = LayerNorm(self.c_z)
		
		# Initialize CountSketch random maps for Count-HODLR
		if self.use_count_hodlr:
			# hash_map: [c_hidden] → int in [0, sketch_rank-1]
			# Use random permutation + modulo for UNIFORM bucket assignment
			# (torch.randint creates empty buckets when r ≈ c_hidden!)
			# sign_map: [c_hidden] → float in {-1.0, 1.0}
			rng = torch.Generator().manual_seed(sketch_seed)
			perm = torch.randperm(self.c_hidden, generator=rng, dtype=torch.int32)
			hash_map = (perm % self.sketch_rank).to(torch.int32)
			sign_map = (
				torch.randint(0, 2, (self.c_hidden,), generator=rng).float() * 2.0 - 1.0
			)
			self.register_buffer('hash_map', hash_map)
			self.register_buffer('sign_map', sign_map)

			# Output normalization and projection for sketched dimensions
			self.layer_norm_out = LayerNorm(self.sketch_rank)
			self.layer_norm_out_exact = LayerNorm(self.c_hidden)  # fallback when N < min_tokens
		elif self.use_sad_hodlr:
			# SAD-HODLR: always uses c_hidden-dimensional output (no sketch)
			self.layer_norm_out = LayerNorm(self.c_hidden)
			self.layer_norm_out_exact = self.layer_norm_out  # same LN, no separate fallback
		else:
			self.layer_norm_out = LayerNorm(self.c_hidden)
			self.layer_norm_out_exact = None

		# Count-HODLR: separate output path for exact diagonal blocks (c_hidden → c_z)
		if self.use_count_hodlr:
			self.count_hodlr_layer_norm_diag = LayerNorm(self.c_hidden)
			self.count_hodlr_linear_z_diag = Linear(self.c_hidden, self.c_z, **linear_init_params.linear_z)

		# Fused input projections.
		self.linear_ab_p = Linear(
			self.c_z, self.c_hidden * 2, **linear_init_params.linear_ab_p
		)
		self.linear_ab_g = Linear(
			self.c_z, self.c_hidden * 2, **linear_init_params.linear_ab_g
		)

		# Output projection and gating.
		if self.use_count_hodlr:
			# Project from sketch_rank back to c_z (HODLR path)
			self.linear_z = Linear(self.sketch_rank, self.c_z, **linear_init_params.linear_z)
			# Exact fallback path (N < min_tokens): project from c_hidden → c_z
			self.linear_z_exact = Linear(self.c_hidden, self.c_z, **linear_init_params.linear_z)
		elif self.use_sad_hodlr:
			# SAD-HODLR: always project from c_hidden → c_z (no sketch rank)
			self.linear_z = Linear(self.c_hidden, self.c_z, **linear_init_params.linear_z)
			self.linear_z_exact = self.linear_z  # same linear, no separate fallback
		else:
			self.linear_z = Linear(self.c_hidden, self.c_z, **linear_init_params.linear_z)
			self.linear_z_exact = None
		
		self.linear_g = Linear(self.c_z, self.c_z, **linear_init_params.linear_g)

		self.sigmoid = nn.Sigmoid()

	def get_backend_status(self) -> dict:
		return {
			"last_combine_backend": self.last_combine_backend,
			"use_bmm": self.use_bmm,
			"use_prepacked_bmm": self.use_prepacked_bmm,
			"use_cutedsl_bmm": self.use_cutedsl_bmm,

		}

	@torch.no_grad()
	def load_from_original(self, ref: nn.Module) -> None:
		"""Load weights from OF3 triangle multiplicative update variants."""
		self.layer_norm_in.weight.copy_(ref.layer_norm_in.weight)
		self.layer_norm_in.bias.copy_(ref.layer_norm_in.bias)

		# When HODLR is active, layer_norm_out and linear_z live in sketch space
		# (size=sketch_rank) which differs from the checkpoint's c_hidden. Skip
		# them — they are randomly initialised projection layers for the sketch
		# output path and cannot be loaded from the original checkpoint.
		if not self.use_count_hodlr:
			self.layer_norm_out.weight.copy_(ref.layer_norm_out.weight)
			self.layer_norm_out.bias.copy_(ref.layer_norm_out.bias)
			self.linear_z.weight.copy_(ref.linear_z.weight)
			if self.linear_z.bias is not None and ref.linear_z.bias is not None:
				self.linear_z.bias.copy_(ref.linear_z.bias)
		else:
			# HODLR active: sketch layer_norm_out + linear_z are randomly init'd.
			# But layer_norm_out_exact + linear_z_exact match the checkpoint's c_hidden size.
			self.layer_norm_out_exact.weight.copy_(ref.layer_norm_out.weight)
			self.layer_norm_out_exact.bias.copy_(ref.layer_norm_out.bias)
			self.linear_z_exact.weight.copy_(ref.linear_z.weight)
			if self.linear_z_exact.bias is not None and ref.linear_z.bias is not None:
				self.linear_z_exact.bias.copy_(ref.linear_z.bias)

			# The HODLR diagonal-block projection layers also operate at c_hidden→c_z
			# and CAN be loaded from the checkpoint.
			self.count_hodlr_layer_norm_diag.weight.copy_(ref.layer_norm_out.weight)
			self.count_hodlr_layer_norm_diag.bias.copy_(ref.layer_norm_out.bias)
			self.count_hodlr_linear_z_diag.weight.copy_(ref.linear_z.weight)
			if self.count_hodlr_linear_z_diag.bias is not None and ref.linear_z.bias is not None:
				self.count_hodlr_linear_z_diag.bias.copy_(ref.linear_z.bias)

		self.linear_g.weight.copy_(ref.linear_g.weight)
		if self.linear_g.bias is not None and ref.linear_g.bias is not None:
			self.linear_g.bias.copy_(ref.linear_g.bias)

		# Support loading from either separate or fused projection variants.
		if hasattr(ref, "linear_ab_p") and hasattr(ref, "linear_ab_g"):
			self.linear_ab_p.weight.copy_(ref.linear_ab_p.weight)
			self.linear_ab_g.weight.copy_(ref.linear_ab_g.weight)
			if self.linear_ab_p.bias is not None and ref.linear_ab_p.bias is not None:
				self.linear_ab_p.bias.copy_(ref.linear_ab_p.bias)
			if self.linear_ab_g.bias is not None and ref.linear_ab_g.bias is not None:
				self.linear_ab_g.bias.copy_(ref.linear_ab_g.bias)
		else:
			# TriangleMultiplicativeUpdate stores separate a/b projections.
			self.linear_ab_p.weight.copy_(
				torch.cat([ref.linear_a_p.weight, ref.linear_b_p.weight], dim=0)
			)
			self.linear_ab_g.weight.copy_(
				torch.cat([ref.linear_a_g.weight, ref.linear_b_g.weight], dim=0)
			)
			if self.linear_ab_p.bias is not None:
				bias_a_p = (
					ref.linear_a_p.bias
					if ref.linear_a_p.bias is not None
					else torch.zeros(self.c_hidden, device=self.linear_ab_p.weight.device)
				)
				bias_b_p = (
					ref.linear_b_p.bias
					if ref.linear_b_p.bias is not None
					else torch.zeros(self.c_hidden, device=self.linear_ab_p.weight.device)
				)
				self.linear_ab_p.bias.copy_(torch.cat([bias_a_p, bias_b_p], dim=0))
			if self.linear_ab_g.bias is not None:
				bias_a_g = (
					ref.linear_a_g.bias
					if ref.linear_a_g.bias is not None
					else torch.zeros(self.c_hidden, device=self.linear_ab_g.weight.device)
				)
				bias_b_g = (
					ref.linear_b_g.bias
					if ref.linear_b_g.bias is not None
					else torch.zeros(self.c_hidden, device=self.linear_ab_g.weight.device)
				)
				self.linear_ab_g.bias.copy_(torch.cat([bias_a_g, bias_b_g], dim=0))

	def _prepare_bmm_operands(self, a: torch.Tensor, b: torch.Tensor):
		# a, b: [*, N, N, C_hidden]
		*batch_dims, n1, n2, c = a.shape
		assert n1 == n2, "Pair grid must be square on the last 2 dims"
		n = n1
		ndim = len(batch_dims)

		if self.outgoing:
			# [*, C, i, k] and [*, C, k, j]
			a_perm = a.permute(*range(ndim), ndim+2, ndim, ndim+1).contiguous()
			b_perm = b.permute(*range(ndim), ndim+2, ndim+1, ndim).contiguous()
		else:
			# [*, C, k, i] and [*, C, j, k]
			a_perm = a.permute(*range(ndim), ndim+2, ndim+1, ndim).contiguous()
			b_perm = b.permute(*range(ndim), ndim+2, ndim, ndim+1).contiguous()

		batch = math.prod(batch_dims) if ndim > 0 else 1
		a_bmm = a_perm.reshape(batch * c, n, n)
		b_bmm = b_perm.reshape(batch * c, n, n)
		return a_bmm, b_bmm, batch_dims, n, c

	def _combine_projections_bmm(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
		a_bmm, b_bmm, batch_dims, n, c = self._prepare_bmm_operands(a, b)
		x = torch.bmm(a_bmm, b_bmm)
		ndim = len(batch_dims)
		x = x.reshape(*batch_dims, c, n, n)
		x = x.permute(*range(ndim), ndim+1, ndim+2, ndim).contiguous()
		return x

	def _can_use_cutedsl_bmm(self, a: torch.Tensor, b: torch.Tensor) -> bool:
		if not (self.use_bmm and self.use_cutedsl_bmm and not self.use_prepacked_bmm):
			return False
		if not _CUTE_TRI_MUL_AVAILABLE:
			return False
		if not (a.is_cuda and b.is_cuda and a.device == b.device):
			return False
		if a.dtype != b.dtype or a.dtype not in (torch.float16, torch.bfloat16):
			return False
		if a.requires_grad or b.requires_grad:
			return False
		if torch.cuda.get_device_capability(a.device)[0] < 8:
			return False
		if a.shape[-3] != a.shape[-2] or b.shape[-3] != b.shape[-2]:
			return False
		if a.shape[-3] != b.shape[-3] or a.shape[-1] != b.shape[-1]:
			return False
		if a.shape[-3] % _cutedsl_divisibility(a.dtype) != 0:
			return False
		return True

	def _combine_projections_cutedsl(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
		a_bmm, b_bmm, batch_dims, n, c = self._prepare_bmm_operands(a, b)
		c_bmm = torch.empty((a_bmm.shape[0], n, n), device=a.device, dtype=a.dtype)
		cutlass_dtype = _cutlass_dtype_for_torch(a.dtype)
		mA = _wrap_cutedsl_a(a_bmm, cutlass_dtype)
		mB = _wrap_cutedsl_b(b_bmm, cutlass_dtype)
		mC = _wrap_cutedsl_c(c_bmm, cutlass_dtype)
		compiled = _get_compiled_cutedsl_gemm(mA, mB, mC, a.dtype, a.device)
		compiled(mA, mB, mC)
		x = c_bmm.reshape(*batch_dims, c, n, n)
		x = x.permute(*range(len(batch_dims)), 2, 3, 1).contiguous()
		return x

	def _prepare_bmm_operands_from_ab(self, ab: torch.Tensor):
		# ab: [*, N, N, 2*C_hidden], returns tensors directly in bmm-ready shape.
		*batch_dims, n1, n2, two_c = ab.shape
		assert n1 == n2, "Pair grid must be square on the last 2 dims"
		n = n1
		c = two_c // 2
		batch = math.prod(batch_dims) if len(batch_dims) > 0 else 1

		if self.outgoing:
			a_view = ab[..., :c].permute(*range(len(batch_dims)), 3, 1, 2)
			b_view = ab[..., c:].permute(*range(len(batch_dims)), 3, 2, 1)
		else:
			a_view = ab[..., :c].permute(*range(len(batch_dims)), 3, 2, 1)
			b_view = ab[..., c:].permute(*range(len(batch_dims)), 3, 1, 2)

		a_bmm = torch.empty((batch * c, n, n), device=ab.device, dtype=ab.dtype)
		b_bmm = torch.empty((batch * c, n, n), device=ab.device, dtype=ab.dtype)
		a_bmm.copy_(a_view.reshape(batch * c, n, n))
		b_bmm.copy_(b_view.reshape(batch * c, n, n))

		return a_bmm, b_bmm, batch_dims, n, c

	def _combine_prepacked_bmm(
		self,
		a_bmm: torch.Tensor,
		b_bmm: torch.Tensor,
		batch_dims,
		n: int,
		c: int,
	) -> torch.Tensor:
		x = torch.bmm(a_bmm, b_bmm)
		x = x.reshape(*batch_dims, c, n, n)
		x = x.permute(*range(len(batch_dims)), 2, 3, 1).contiguous()
		return x

	def _combine_projections_einsum(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
		if self.outgoing:
			a = a.permute(*range(a.ndim - 3), -1, -3, -2)
			b = b.permute(*range(b.ndim - 3), -1, -2, -3)
		else:
			a = a.permute(*range(a.ndim - 3), -1, -2, -3)
			b = b.permute(*range(b.ndim - 3), -1, -3, -2)
		x = torch.einsum("...ij,...jk->...ik", a, b)
		x = x.permute(*range(x.ndim - 3), -2, -1, -3).contiguous()
		return x

	# =========================================================================
	@torch.no_grad()
	def profile_breakdown(self, z: torch.Tensor, mask: torch.Tensor | None = None, iters: int = 30) -> dict:
		if mask is None:
			mask = z.new_ones(z.shape[:-1])
		mask = mask.unsqueeze(-1)

		z_norm = self.layer_norm_in(z)

		def bench(fn):
			for _ in range(10):
				fn()
			torch.cuda.synchronize()
			t0 = time.perf_counter()
			for _ in range(iters):
				fn()
			torch.cuda.synchronize()
			return (time.perf_counter() - t0) * 1000 / iters

		def run_proj():
			ab_local = self.sigmoid(self.linear_ab_g(z_norm))
			ab_local = ab_local * self.linear_ab_p(z_norm)
			return ab_local * mask

		ab = run_proj()

		prepack_ms = None
		combine_mm_ms = None

		if self.use_bmm and self.use_prepacked_bmm:
			def run_prepack_only():
				return self._prepare_bmm_operands_from_ab(ab)

			packed_once = run_prepack_only()

			def run_mm_only():
				return self._combine_prepacked_bmm(*packed_once)

			prepack_ms = bench(run_prepack_only)
			combine_mm_ms = bench(run_mm_only)
			x = run_mm_only()
			combine_ms = prepack_ms + combine_mm_ms
		elif self._can_use_cutedsl_bmm(*torch.chunk(ab, 2, dim=-1)):
			def run_combine():
				a_local, b_local = torch.chunk(ab, 2, dim=-1)
				return self._combine_projections_cutedsl(a_local, b_local)

			combine_ms = bench(run_combine)
			x = run_combine()
		else:
			def run_combine():
				a_local, b_local = torch.chunk(ab, 2, dim=-1)
				if self.use_bmm:
					return self._combine_projections_bmm(a_local, b_local)
				return self._combine_projections_einsum(a_local, b_local)

			combine_ms = bench(run_combine)
			x = run_combine()

		def run_out():
			x_local = self.layer_norm_out(x)
			x_local = self.linear_z(x_local)
			g_local = self.sigmoid(self.linear_g(z_norm))
			return x_local * g_local

		return {
			"proj_ms": bench(run_proj),
			"combine_ms": combine_ms,
			"prepack_ms": prepack_ms,
			"combine_mm_ms": combine_mm_ms,
			"out_ms": bench(run_out),
			"backend": self.get_backend_status(),
		}

	def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None, inplace_safe: bool = False, _add_with_inplace: bool = False, use_cueq_triangle_kernels: bool = False) -> torch.Tensor:
		# z: [*, N, N, C_z]
		if mask is None:
			mask = z.new_ones(z.shape[:-1])

		# === cuEquivariance exact fused TMU (highest priority) ================
		if (self.use_cueq or use_cueq_triangle_kernels) and _CUEQ_AVAILABLE:
			self.last_combine_backend = "cuequivariance"
			direction = "outgoing" if self.outgoing else "incoming"
			return _cueq_tmu(
				x=z,
				direction=direction,
				mask=mask,
				norm_in_weight=self.layer_norm_in.weight,
				norm_in_bias=self.layer_norm_in.bias,
				p_in_weight=self.linear_ab_p.weight,
				p_in_bias=self.linear_ab_p.bias,
				g_in_weight=self.linear_ab_g.weight,
				g_in_bias=self.linear_ab_g.bias,
				norm_out_weight=self.layer_norm_out_exact.weight if self.layer_norm_out_exact is not None else self.layer_norm_out.weight,
				norm_out_bias=self.layer_norm_out_exact.bias if self.layer_norm_out_exact is not None else self.layer_norm_out.bias,
				p_out_weight=self.linear_z_exact.weight if self.linear_z_exact is not None else self.linear_z.weight,
				p_out_bias=self.linear_z_exact.bias if self.linear_z_exact is not None else self.linear_z.bias,
				g_out_weight=self.linear_g.weight,
				g_out_bias=self.linear_g.bias,
			)

		# =====================================================================

		mask = mask.unsqueeze(-1)

		z_norm = self.layer_norm_in(z)
		N_seq = z.shape[-2]

		# === SAD-HODLR Fast Path (shifted anchor-dilated, no pooling/random) ===
		if self.use_sad_hodlr and N_seq >= self.count_hodlr_min_tokens:
			ab = self.sigmoid(self.linear_ab_g(z_norm))
			ab = ab * self.linear_ab_p(z_norm)
			ab = ab * mask
			a, b = torch.chunk(ab, 2, dim=-1)  # each: [*, N, N, c_hidden] — GATED

			from sad_hodlr_tmu import sad_hodlr_tmu_forward

			result = sad_hodlr_tmu_forward(
				a, b,
				layer_idx=self.layer_idx,
				dilation=self.sad_dilation,
				anchor_width=self.sad_anchor_width,
				block_size=self.count_hodlr_block_size,
				outgoing=self.outgoing,
				total_tmu_layers=self.total_tmu_layers,
			)

			if result is not None:
				# SAD-HODLR accepted (we're in refinement range, or standalone mode)
				self.last_combine_backend = f"sad-hodlr-d{self.sad_dilation}"
				x_sad, diag_blocks = result
				# Splice exact diagonal blocks
				for s, e, blk in diag_blocks:
					x_sad[..., s:e, s:e, :] = blk
				# Output projection with checkpoint weights
				x = self.layer_norm_out_exact(x_sad)
				x = self.linear_z_exact(x)
				g = self.sigmoid(self.linear_g(z_norm))
				return x * g
			# else: depth-gating said "use exact" — fall through to standard path

		# === Count-HODLR / Nyström Fast Path ===
		# Only activate for sequences long enough for the approximation to be valid.
		if (self.use_count_hodlr or self.use_nystrom) and N_seq >= self.count_hodlr_min_tokens:
			# Compute GATED projections (gate + projection applied BEFORE sketching)
			ab = self.sigmoid(self.linear_ab_g(z_norm))
			ab = ab * self.linear_ab_p(z_norm)
			ab = ab * mask
			a, b = torch.chunk(ab, 2, dim=-1)  # each: [*, N, N, c_hidden] — GATED

			import pairformer_cute_cs_tmu as _ch

			if self.use_nystrom:
				self.last_combine_backend = f"nystrom-d{self.sampling_divisor}"
				layer_seed = getattr(self, 'sketch_seed', 42)
				x_nystrom, diag_blocks = _ch.nystrom_tmu_forward(
					a, b,
					sampling_divisor=self.sampling_divisor,
					block_size=self.count_hodlr_block_size,
					outgoing=self.outgoing,
					rng_seed=layer_seed,
				)
				# x_nystrom is already [*, N, N, c_hidden] — no unsketch
				for s, e, blk in diag_blocks:
					x_nystrom[..., s:e, s:e, :] = blk
				x = self.layer_norm_out_exact(x_nystrom)
				x = self.linear_z_exact(x)
				g = self.sigmoid(self.linear_g(z_norm))
				x = x * g
				return x

			self.last_combine_backend = "count-hodlr-v2"
			z_sketched, diag_blocks = _ch.count_hodlr_tmu_forward_v2(
				a, b,
				self.hash_map, self.sign_map,
				self.sketch_rank,
				self.count_hodlr_block_size,
				self.outgoing,
			)
			# z_sketched: [*, N, N, sketch_rank]
			# diag_blocks: list of (s, e, blk) where blk is [*, B, B, c_hidden]

			# Phase 4: Unsketch → c_hidden space (unbiased estimator of exact bmm)
			x = _ch.countsketch_unsketch(
				z_sketched, self.hash_map, self.sign_map, self.c_hidden
			)  # [*, N, N, c_hidden]

			# Phase 5: Splice exact diagonal blocks BEFORE output projection
			# All entries (sketched + exact) now share the same checkpoint LN+Linear
			for s, e, blk in diag_blocks:
				x[..., s:e, s:e, :] = blk  # splice in c_hidden space

			# Phase 6: Output projection with CHECKPOINT weights (no random layers)
			x = self.layer_norm_out_exact(x)   # checkpoint LN: c_hidden → c_hidden
			x = self.linear_z_exact(x)          # checkpoint Linear: c_hidden → c_z

			# Outer gate
			g = self.sigmoid(self.linear_g(z_norm))
			x = x * g
			return x

		# === Standard O(N^3) Paths ===
		# Fused input projection path.
		ab = self.sigmoid(self.linear_ab_g(z_norm))
		ab = ab * self.linear_ab_p(z_norm)
		ab = ab * mask

		if self.use_bmm:
			if self.use_prepacked_bmm:
				self.last_combine_backend = "bmm-prepacked"
				packed = self._prepare_bmm_operands_from_ab(ab)
				x = self._combine_prepacked_bmm(*packed)
			elif self._can_use_cutedsl_bmm(*torch.chunk(ab, 2, dim=-1)):
				self.last_combine_backend = "cutedsl-gemm"
				a, b = torch.chunk(ab, 2, dim=-1)
				x = self._combine_projections_cutedsl(a, b)
			else:
				self.last_combine_backend = "bmm"
				a, b = torch.chunk(ab, 2, dim=-1)
				x = self._combine_projections_bmm(a, b)
		else:
			self.last_combine_backend = "einsum"
			a, b = torch.chunk(ab, 2, dim=-1)
			x = self._combine_projections_einsum(a, b)

		if self.use_count_hodlr:
			# Fallthrough: N < min_tokens → use exact-sized LayerNorm/Linear
			x = self.layer_norm_out_exact(x)
			x = self.linear_z_exact(x)
		else:
			x = self.layer_norm_out(x)
			x = self.linear_z(x)

		g = self.sigmoid(self.linear_g(z_norm))
		x = x * g
		return x


class TriangularMultiplicationOutgoingV2(TriangularMultiplicativeUpdateV2):
	__init__ = partialmethod(TriangularMultiplicativeUpdateV2.__init__, outgoing=True)


class TriangularMultiplicationIncomingV2(TriangularMultiplicativeUpdateV2):
	__init__ = partialmethod(TriangularMultiplicativeUpdateV2.__init__, outgoing=False)


# Legacy typo aliases kept for compatibility.
TrinauglarMultiplicativeUpdateV2 = TriangularMultiplicativeUpdateV2
TrinauglarMultiplicationOutgoingV2 = TriangularMultiplicationOutgoingV2
TrinauglarMultiplicationIncomingV2 = TriangularMultiplicationIncomingV2

__all__ = [
	"TriangularMultiplicativeUpdateV2",
	"TriangularMultiplicationOutgoingV2",
	"TriangularMultiplicationIncomingV2",
	"TrinauglarMultiplicativeUpdateV2",
	"TrinauglarMultiplicationOutgoingV2",
	"TrinauglarMultiplicationIncomingV2",
]
