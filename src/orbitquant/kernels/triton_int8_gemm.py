"""INT8 x INT8 GEMM with the scale epilogue fused (Triton).

The large-row W4A4 path used ``torch._int_mm`` (int32 result in global memory) followed by a
separate scale kernel. On GeForce cards the int32 round trip costs as much as a quarter of the
GEMM; this kernel keeps the accumulator in registers and writes the scaled result in the output
dtype. Integer accumulation is exact, and the epilogue multiplies in the same order as the
kernels it replaces, so the plain epilogue is bit-identical to them:

* ``scale_mode=0`` (OrbitQuant W4A4 surrogates): ``((acc * a_scale) * b_scale) * alpha + bias``
* ``scale_mode=1`` (per-row INT8, ``Int8RowLinear``): ``acc * (a_scale * b_scale) + bias``

Optional epilogues fuse the elementwise work that follows a projection in DiT blocks. Each
rounds to bf16 exactly where the eager ops it replaces do:

* ``EPILOGUE_SWIGLU``: rows of ``b`` interleave gate and up in chunks of ``BLOCK_N // 2``;
  the kernel writes ``bf16(silu(bf16(gate))) * bf16(up)`` (half as many columns).
* ``EPILOGUE_RESIDUAL_GATE``: ``out = res + bf16(gate[n] * bf16(y))`` (in place allowed); the
  gate may be selected per row from a table (``gate_index``).
* ``EPILOGUE_SIGMOID_TAIL``: columns ``>= sig_from`` store ``sigmoid(bf16(y))``.
* ``EPILOGUE_GELU_TANH``: ``gelu_tanh(bf16(y))``.
* ``EPILOGUE_SITU``: the SwiGLU layout with MOSS-Image's soft-capped unit,
  ``bf16(4 tanh(g / 4) * sigmoid(g)) * bf16(25 tanh(u / 25))``.
"""

from __future__ import annotations

import inspect

import torch

from orbitquant.kernels.sm75 import (
    preferred_float_dtype,
    sm75_gemm_chunk_rows,
    supports_triton_int8_dot,
)
from orbitquant.kernels.triton_cuda import _load_triton

triton, tl = _load_triton()

from triton.language.extra import libdevice  # noqa: E402

EPILOGUE_PLAIN = 0
EPILOGUE_SWIGLU = 1
EPILOGUE_RESIDUAL_GATE = 2
EPILOGUE_SIGMOID_TAIL = 3
EPILOGUE_GELU_TANH = 4
EPILOGUE_SITU = 5
EPILOGUE_GELU_ERF = 6
_PAIRED = (EPILOGUE_SWIGLU, EPILOGUE_SITU)

# The SwiGLU epilogue pairs gate/up halves inside one N tile; weights packed for it interleave
# rows in chunks of this size.
SWIGLU_INTERLEAVE = 128

_SHAPES = [
    (128, 128, 64, 4, 4),
    (128, 128, 128, 4, 3),
    (128, 128, 128, 8, 3),
    (128, 256, 64, 8, 3),
    (256, 128, 64, 8, 3),
    (64, 256, 128, 4, 3),
    (128, 64, 128, 4, 4),
    (64, 128, 128, 4, 4),
]


def autotune(configs, key, restore_value=None):
    """``triton.autotune`` that stores its choices in the Triton cache, so a restarted process
    does not benchmark every configuration again (when the installed Triton supports it)."""
    extra = {}
    if "cache_results" in inspect.signature(triton.autotune).parameters:
        extra["cache_results"] = True
    if restore_value:
        extra["restore_value"] = restore_value
    return triton.autotune(configs=configs, key=key, **extra)


def _configs(block_n: int | None = None):
    return [
        triton.Config(
            {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8},
            num_warps=warps,
            num_stages=stages,
        )
        for bm, bn, bk, warps, stages in _SHAPES
        if block_n is None or bn == block_n
    ]


@triton.jit
def _bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _round_low(x, USE_FP16: tl.constexpr):
    if USE_FP16:
        return x.to(tl.float16).to(tl.float32)
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _clamp_store(y, dst_ptr, mask, USE_FP16: tl.constexpr):
    if USE_FP16:
        y = tl.minimum(tl.maximum(y, -65504.0), 65504.0)
    tl.store(dst_ptr, y.to(dst_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _int32_epilogue_paired_kernel(
    acc_ptr,
    out_ptr,
    a_scale_ptr,
    b_scale_ptr,
    bias_ptr,
    M,
    N,
    stride_am,
    stride_om,
    col_offset,
    alpha,
    HAS_BIAS: tl.constexpr,
    SCALE_MODE: tl.constexpr,
    EPILOGUE: tl.constexpr,
    USE_FP16: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HALF_CHUNK: tl.constexpr,
):
    """Fused INT32->scaled SwiGLU/SiTU epilogue for cuBLASLt INT8 GEMM on SM75."""
    pid_m = tl.program_id(0)
    pid_p = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, HALF_CHUNK)
    mask_m = offs_m < M
    g_cols = pid_p * (2 * HALF_CHUNK) + offs_c
    u_cols = g_cols + HALF_CHUNK
    mask_g = mask_m[:, None] & (g_cols[None, :] < N)
    mask_u = mask_m[:, None] & (u_cols[None, :] < N)

    acc_rows = offs_m[:, None].to(tl.int64) * stride_am
    g_acc = tl.load(acc_ptr + acc_rows + g_cols[None, :], mask=mask_g, other=0).to(tl.float32)
    u_acc = tl.load(acc_ptr + acc_rows + u_cols[None, :], mask=mask_u, other=0).to(tl.float32)

    a_s = tl.load(a_scale_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    bg_s = tl.load(b_scale_ptr + g_cols, mask=g_cols < N, other=0.0).to(tl.float32)
    bu_s = tl.load(b_scale_ptr + u_cols, mask=u_cols < N, other=0.0).to(tl.float32)
    if SCALE_MODE == 1:
        g = g_acc * (a_s[:, None] * bg_s[None, :])
        u = u_acc * (a_s[:, None] * bu_s[None, :])
    else:
        g = g_acc * a_s[:, None] * bg_s[None, :] * alpha
        u = u_acc * a_s[:, None] * bu_s[None, :] * alpha
    if HAS_BIAS:
        g += tl.load(bias_ptr + g_cols, mask=g_cols < N, other=0.0).to(tl.float32)[None, :]
        u += tl.load(bias_ptr + u_cols, mask=u_cols < N, other=0.0).to(tl.float32)[None, :]

    if not USE_FP16:
        g = _bf16(g)
        u = _bf16(u)
    if EPILOGUE == 1:
        silu_g = libdevice.div_rn(g, 1.0 + libdevice.exp(-g))
        h = (_bf16(silu_g) if not USE_FP16 else silu_g) * u
    else:
        soft = 4.0 * libdevice.tanh(g * 0.25)
        sig = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g))
        cap = 25.0 * libdevice.tanh(libdevice.div_rn(u, 25.0))
        if not USE_FP16:
            soft = _bf16(soft)
            cap = _bf16(cap)
            h = _bf16(soft * sig) * cap
        else:
            h = soft * sig * cap

    out_cols = col_offset + pid_p * HALF_CHUNK + offs_c
    out_rows = offs_m[:, None].to(tl.int64) * stride_om
    out_mask = mask_m[:, None] & (out_cols[None, :] < col_offset + N // 2)
    _clamp_store(h, out_ptr + out_rows + out_cols[None, :], out_mask, USE_FP16)


@triton.jit
def _int32_epilogue_plain_kernel(
    acc_ptr,
    out_ptr,
    a_scale_ptr,
    b_scale_ptr,
    bias_ptr,
    res_ptr,
    gate_ptr,
    gate_index_ptr,
    M,
    N,
    stride_am,
    stride_om,
    col_offset,
    gate_stride,
    alpha,
    sig_from,
    HAS_BIAS: tl.constexpr,
    SCALE_MODE: tl.constexpr,
    EPILOGUE: tl.constexpr,
    GATE_INDEXED: tl.constexpr,
    USE_FP16: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused INT32->scaled plain/residual-gate/activation epilogue for cuBLASLt INT8 on SM75."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    acc = tl.load(
        acc_ptr + offs_m[:, None].to(tl.int64) * stride_am + offs_n[None, :], mask=mask, other=0
    ).to(tl.float32)
    a_s = tl.load(a_scale_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    b_s = tl.load(b_scale_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    if SCALE_MODE == 1:
        y = acc * (a_s[:, None] * b_s[None, :])
    else:
        y = acc * a_s[:, None] * b_s[None, :] * alpha
    if HAS_BIAS:
        y += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]

    rows = offs_m[:, None].to(tl.int64) * stride_om
    cols = (col_offset + offs_n)[None, :]
    if EPILOGUE == 2:
        if GATE_INDEXED:
            gate_rows = tl.load(gate_index_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)
            gate = tl.load(
                gate_ptr + gate_rows[:, None] * gate_stride + cols, mask=mask, other=0.0
            ).to(tl.float32)
        else:
            gate = tl.load(gate_ptr + col_offset + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            gate = gate[None, :]
        res = tl.load(res_ptr + rows + cols, mask=mask, other=0.0).to(tl.float32)
        out = res + (gate * y if USE_FP16 else _bf16(gate * _bf16(y)))
        _clamp_store(out, out_ptr + rows + cols, mask, USE_FP16)
    elif EPILOGUE == 3 or EPILOGUE == 4 or EPILOGUE == 6:
        if not USE_FP16:
            y = _bf16(y)
        if EPILOGUE == 4:
            inner = 0.7978845608028654 * (y + 0.044715 * y * y * y)
            y = 0.5 * y * (1.0 + libdevice.tanh(inner))
        elif EPILOGUE == 6:
            y = 0.5 * y * (1.0 + libdevice.erf(y * 0.7071067811865476))
        else:
            sig = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-y))
            y = tl.where(offs_n[None, :] >= sig_from, sig, y)
        _clamp_store(y, out_ptr + rows + cols, mask, USE_FP16)
    else:
        _clamp_store(y, out_ptr + rows + cols, mask, USE_FP16)


def _int_mm_safe(a_chunk: torch.Tensor, b_t: torch.Tensor) -> torch.Tensor:
    """Run cuBLASLt INT8 ``a_chunk @ b_t`` via ``torch._int_mm`` with padding for small M."""
    cur_m, k = a_chunk.shape
    n = b_t.shape[1]
    if k % 8 == 0 and n % 8 == 0:
        if cur_m > 16 and cur_m % 8 == 0:
            return torch._int_mm(a_chunk, b_t)
        pad_m = max(32, ((cur_m + 7) // 8) * 8)
        padded = torch.zeros((pad_m, k), device=a_chunk.device, dtype=torch.int8)
        padded[:cur_m].copy_(a_chunk)
        return torch._int_mm(padded, b_t)[:cur_m]
    # Defensive fallback for non-multiple-of-8 dimensions (not hit by MiniMax-H3).
    return torch.matmul(a_chunk.to(torch.float32), b_t.to(torch.float32)).round().to(torch.int32)


def _matmul_int8_scaled_sm75(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    *,
    alpha: float,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    col_offset: int,
    scale_mode: int,
    epilogue: int,
    residual: torch.Tensor | None,
    gate: torch.Tensor | None,
    gate_index: torch.Tensor | None,
    sig_from: int,
) -> torch.Tensor:
    """SM75 (Turing) path: chunked cuBLASLt INT8 Tensor Core GEMM + fused Triton epilogue."""
    rows, _ = a.shape
    n = b.shape[0]
    b_t = b.t()
    use_fp16 = out.dtype == torch.float16
    chunk_m = sm75_gemm_chunk_rows()
    paired = epilogue in _PAIRED
    block_m = 32
    block_n = 128

    for start in range(0, rows, chunk_m):
        stop = min(start + chunk_m, rows)
        cur_m = stop - start
        acc = _int_mm_safe(a[start:stop], b_t)
        out_slice = out[start:stop]
        a_scale_slice = a_scale[start:stop]
        if paired:
            grid = (triton.cdiv(cur_m, block_m), n // (2 * SWIGLU_INTERLEAVE))
            _int32_epilogue_paired_kernel[grid](
                acc,
                out_slice,
                a_scale_slice,
                b_scale,
                bias if bias is not None else a_scale_slice,
                cur_m,
                n,
                acc.stride(0),
                out_slice.stride(0),
                int(col_offset),
                float(alpha),
                HAS_BIAS=bias is not None,
                SCALE_MODE=int(scale_mode),
                EPILOGUE=int(epilogue),
                USE_FP16=use_fp16,
                BLOCK_M=block_m,
                HALF_CHUNK=SWIGLU_INTERLEAVE,
                num_warps=4,
                num_stages=1,
            )
        else:
            res_slice = residual[start:stop] if residual is not None else out_slice
            gi_slice = gate_index[start:stop] if gate_index is not None else a_scale_slice
            grid = (triton.cdiv(cur_m, block_m), triton.cdiv(n, block_n))
            _int32_epilogue_plain_kernel[grid](
                acc,
                out_slice,
                a_scale_slice,
                b_scale,
                bias if bias is not None else a_scale_slice,
                res_slice,
                gate if gate is not None else a_scale_slice,
                gi_slice,
                cur_m,
                n,
                acc.stride(0),
                out_slice.stride(0),
                int(col_offset),
                gate.stride(0) if gate_index is not None else 0,
                float(alpha),
                int(sig_from),
                HAS_BIAS=bias is not None,
                SCALE_MODE=int(scale_mode),
                EPILOGUE=int(epilogue),
                GATE_INDEXED=gate_index is not None,
                USE_FP16=use_fp16,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                num_warps=4,
                num_stages=1,
            )
    return out


@triton.jit
def _int8_scaled_gemm_body(
    a_ptr,
    b_ptr,
    out_ptr,
    a_scale_ptr,
    b_scale_ptr,
    bias_ptr,
    res_ptr,
    gate_ptr,
    gate_index_ptr,
    M,
    N,
    K,
    stride_om,
    col_offset,
    gate_stride,
    M_BUCKET,
    alpha,
    sig_from,
    HAS_BIAS: tl.constexpr,
    SCALE_MODE: tl.constexpr,
    EPILOGUE: tl.constexpr,
    GATE_INDEXED: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N
    a_ptrs = a_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :]
    b_ptrs = b_ptr + offs_n[None, :].to(tl.int64) * K + offs_k[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
            b = tl.load(b_ptrs, mask=mask_n[None, :], other=0)
        else:
            k_mask = offs_k + k * BLOCK_K < K
            a = tl.load(a_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0)
            b = tl.load(b_ptrs, mask=mask_n[None, :] & k_mask[:, None], other=0)
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    a_s = tl.load(a_scale_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    b_s = tl.load(b_scale_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    if SCALE_MODE == 1:
        y = acc.to(tl.float32) * (a_s[:, None] * b_s[None, :])
    else:
        y = acc.to(tl.float32) * a_s[:, None] * b_s[None, :] * alpha
    if HAS_BIAS:
        y += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    rows = offs_m[:, None].to(tl.int64) * stride_om
    if EPILOGUE == 1 or EPILOGUE == 5:
        pairs = tl.permute(tl.reshape(_bf16(y), (BLOCK_M, 2, BLOCK_N // 2)), (0, 2, 1))
        g, u = tl.split(pairs)
        if EPILOGUE == 1:
            h = _bf16(libdevice.div_rn(g, 1.0 + libdevice.exp(-g))) * u
        else:
            # Each eager bf16 op of the reference rounds once; so does each step here.
            soft = _bf16(4.0 * _bf16(libdevice.tanh(g * 0.25)))
            sig = _bf16(libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g)))
            cap = _bf16(25.0 * _bf16(libdevice.tanh(_bf16(libdevice.div_rn(u, 25.0)))))
            h = _bf16(soft * sig) * cap
        offs_h = col_offset + pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
        tl.store(
            out_ptr + rows + offs_h[None, :],
            h.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & (offs_h[None, :] < col_offset + N // 2),
        )
    elif EPILOGUE == 2:
        cols = (col_offset + offs_n)[None, :]
        mask = mask_m[:, None] & mask_n[None, :]
        if GATE_INDEXED:
            gate_rows = tl.load(gate_index_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)
            gate = tl.load(
                gate_ptr + gate_rows[:, None] * gate_stride + cols, mask=mask, other=0.0
            ).to(tl.float32)
        else:
            gate = tl.load(gate_ptr + col_offset + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            gate = gate[None, :]
        res = tl.load(res_ptr + rows + cols, mask=mask, other=0.0).to(tl.float32)
        out = res + _bf16(gate * _bf16(y))
        tl.store(out_ptr + rows + cols, out.to(out_ptr.dtype.element_ty), mask=mask)
    elif EPILOGUE == 3 or EPILOGUE == 4 or EPILOGUE == 6:
        y = _bf16(y)
        if EPILOGUE == 4:
            inner = 0.7978845608028654 * (y + 0.044715 * y * y * y)
            y = 0.5 * y * (1.0 + libdevice.tanh(inner))
        elif EPILOGUE == 6:
            y = 0.5 * y * (1.0 + libdevice.erf(y * 0.7071067811865476))
        elif pid_n * BLOCK_N >= sig_from:
            y = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-y))
        tl.store(
            out_ptr + rows + (col_offset + offs_n)[None, :],
            y.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )
    else:
        tl.store(
            out_ptr + rows + (col_offset + offs_n)[None, :],
            y.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )


_KEY = ["M_BUCKET", "N", "K", "SCALE_MODE", "HAS_BIAS", "EPILOGUE", "GATE_INDEXED"]
# The residual-gate epilogue usually updates its output in place: every benchmark run of the
# autotuner would add the projection to the residual again.
_int8_scaled_gemm = autotune(_configs(), _KEY, restore_value=["out_ptr"])(_int8_scaled_gemm_body)
_int8_scaled_gemm_swiglu = autotune(_configs(block_n=2 * SWIGLU_INTERLEAVE), _KEY)(
    _int8_scaled_gemm_body
)


def _row_bucket(rows: int) -> int:
    return 1 << max(5, (rows - 1).bit_length())


def matmul_int8_scaled_with_triton(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    *,
    alpha: float = 1.0,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    col_offset: int = 0,
    output_dtype: torch.dtype | None = None,
    scale_mode: int = 0,
    epilogue: int = EPILOGUE_PLAIN,
    residual: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    gate_index: torch.Tensor | None = None,
    sig_from: int = 0,
) -> torch.Tensor:
    """Scaled ``a @ b.T`` for INT8 ``a [M, K]`` and ``b [N, K]``.

    ``out`` may be a wider row-major buffer; the result lands in columns
    ``[col_offset, col_offset + N)`` (``N // 2`` for SwiGLU) so chunked weight decodes write in
    place. The residual-gate epilogue reads ``residual`` with the same layout as ``out`` and may
    alias it; its ``gate`` is a vector over the output columns, or with ``gate_index`` a row-major
    table whose row ``gate_index[m]`` gates output row ``m``.
    """
    if a.dtype != torch.int8 or b.dtype != torch.int8:
        raise ValueError("matmul_int8_scaled_with_triton expects INT8 operands")
    rows, k = a.shape
    n = b.shape[0]
    if b.shape[1] != k:
        raise ValueError(f"inner dimensions differ: {k} vs {b.shape[1]}")
    if epilogue in _PAIRED and n % (2 * SWIGLU_INTERLEAVE):
        raise ValueError(f"gated-unit epilogues need N divisible by {2 * SWIGLU_INTERLEAVE}")
    if epilogue == EPILOGUE_RESIDUAL_GATE and (residual is None or gate is None):
        raise ValueError("residual-gate epilogue needs residual and gate")
    out_cols = n // 2 if epilogue in _PAIRED else n
    if output_dtype is None:
        output_dtype = preferred_float_dtype(a.device)
    if out is None:
        out = torch.empty((rows, out_cols), device=a.device, dtype=output_dtype)
    if rows == 0:
        return out
    if a.stride(1) != 1 or a.stride(0) != k or b.stride(1) != 1 or b.stride(0) != k:
        a = a.contiguous()
        b = b.contiguous()
    if out.stride(-1) != 1:
        raise ValueError("out must be row-major (unit column stride)")
    if residual is not None and residual.stride() != out.stride():
        raise ValueError("residual must share the output layout")
    a_scale = a_scale.to(torch.float32).contiguous()
    b_scale = b_scale.to(torch.float32).contiguous()
    if gate_index is not None and gate.stride(-1) != 1:
        gate = gate.contiguous()
    if not supports_triton_int8_dot(a.device):
        return _matmul_int8_scaled_sm75(
            a,
            b,
            a_scale,
            b_scale,
            alpha=alpha,
            bias=bias,
            out=out,
            col_offset=col_offset,
            scale_mode=scale_mode,
            epilogue=epilogue,
            residual=residual,
            gate=gate,
            gate_index=gate_index,
            sig_from=sig_from,
        )
    kernel = _int8_scaled_gemm_swiglu if epilogue in _PAIRED else _int8_scaled_gemm

    def grid(meta):
        return (triton.cdiv(rows, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)

    kernel[grid](
        a,
        b,
        out,
        a_scale,
        b_scale,
        bias if bias is not None else a_scale,
        residual if residual is not None else out,
        gate if gate is not None else a_scale,
        gate_index if gate_index is not None else a_scale,
        rows,
        n,
        k,
        out.stride(0),
        int(col_offset),
        gate.stride(0) if gate_index is not None else 0,
        _row_bucket(rows),
        float(alpha),
        int(sig_from),
        HAS_BIAS=bias is not None,
        SCALE_MODE=int(scale_mode),
        EPILOGUE=int(epilogue),
        GATE_INDEXED=gate_index is not None,
        EVEN_K=k % 128 == 0,
    )
    return out
