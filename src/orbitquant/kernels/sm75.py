"""Turing (SM75, e.g. RTX 2080 Ti) capability detection and runtime policy helpers.

Turing GPUs have two hard constraints that break Ampere/Ada assumptions in fused OrbitQuant
blocks:

1. No native BF16 tensor cores or BF16 ALU conversions: PyTorch BF16 GEMM/SDPA falls back to
   emulated FP32, and BF16 Triton casts compile to slow bit-twiddling. FP16 tensor cores and
   cuBLASLt INT8 tensor cores (``torch._int_mm``) run at full hardware speed.
2. Triton 3.x ``tl.dot`` on ``int8`` operands fails to lower for ``sm_75`` (MLIR
   ``TritonGPUAccelerateMatmul`` error) and per-SM shared memory is capped at 64 KiB without
   ``cp.async`` multi-stage pipelining.

Setting ``ORBITQUANT_FORCE_SM75=1`` exercises the SM75 dispatch paths on newer GPUs for
numerical verification and regression testing.
"""

from __future__ import annotations

import os
from functools import lru_cache

import torch

SM75_MAX_SHARED_MEMORY_BYTES = 64 * 1024
_SM75_ATTN_MODES = ("auto", "int8", "efficient", "triton_fp16", "sdpa")


def force_sm75_enabled() -> bool:
    """Return True when ``ORBITQUANT_FORCE_SM75`` forces the Turing execution paths."""
    value = os.environ.get("ORBITQUANT_FORCE_SM75", "").strip().lower()
    return value in ("1", "true", "yes", "on")


def _device_index(device: torch.device | int | str | None) -> int | None:
    if not torch.cuda.is_available():
        return None
    if device is None:
        return torch.cuda.current_device()
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type != "cuda":
        return None
    return torch.cuda.current_device() if dev.index is None else int(dev.index)


@lru_cache(maxsize=16)
def _cached_capability(index: int) -> tuple[int, int]:
    return tuple(int(v) for v in torch.cuda.get_device_capability(index))


def cuda_capability(device: torch.device | int | str | None = None) -> tuple[int, int] | None:
    """Return ``(major, minor)`` for a CUDA device, or ``None`` for non-CUDA / unavailable."""
    index = _device_index(device)
    if index is None:
        return None
    return _cached_capability(index)


def is_pre_ampere_cuda(device: torch.device | int | str | None = None) -> bool:
    """Return True for CUDA compute capability < 8.0 (or when forced via env var)."""
    if force_sm75_enabled():
        return _device_index(device) is not None
    cap = cuda_capability(device)
    return cap is not None and cap < (8, 0)


def is_sm75_cuda(device: torch.device | int | str | None = None) -> bool:
    """Return True on Turing SM75 (or when ``ORBITQUANT_FORCE_SM75=1`` on a CUDA device)."""
    if force_sm75_enabled():
        return _device_index(device) is not None
    cap = cuda_capability(device)
    return cap is not None and cap == (7, 5)


def supports_native_bf16(device: torch.device | int | str | None = None) -> bool:
    """Return True when the device has native hardware BF16 support (Ampere SM80+)."""
    if force_sm75_enabled() and _device_index(device) is not None:
        return False
    cap = cuda_capability(device)
    if cap is None:
        return True
    return cap >= (8, 0)


def supports_triton_int8_dot(device: torch.device | int | str | None = None) -> bool:
    """Return True when Triton ``tl.dot(int8, int8, out_dtype=int32)`` lowers on ``device``."""
    return supports_native_bf16(device)


def preferred_float_dtype(device: torch.device | int | str | None = None) -> torch.dtype:
    """Default low-precision floating dtype: FP16 on SM75/pre-Ampere, BF16 on SM80+."""
    return torch.bfloat16 if supports_native_bf16(device) else torch.float16


@lru_cache(maxsize=16)
def _cached_comfy_kitchen_int8(index: int) -> bool:
    try:
        import comfy_kitchen

        return bool(comfy_kitchen.int8_attention_is_available(torch.device("cuda", index)))
    except Exception:
        return False


def supports_comfy_kitchen_int8_attention(device: torch.device | int | str | None = None) -> bool:
    """Return True when ``comfy_kitchen.int8_attention`` native CUDA kernel is available."""
    index = _device_index(device)
    if index is None:
        return False
    return _cached_comfy_kitchen_int8(index)


def sm75_attention_mode(device: torch.device | int | str | None = None) -> str:
    """Preferred attention kernel mode on SM75: ``int8`` (comfy_kitchen CUDA INT8), ``efficient``
    (CUTLASS FP16 SDPA), ``triton_fp16``, or ``sdpa``. Defaults to ``auto`` (``int8`` when
    ``comfy_kitchen`` is available, else ``efficient``)."""
    mode = os.environ.get("ORBITQUANT_SM75_ATTN", "auto").strip().lower()
    if mode not in _SM75_ATTN_MODES:
        raise ValueError(f"ORBITQUANT_SM75_ATTN must be one of {_SM75_ATTN_MODES}, got {mode!r}")
    if mode == "auto":
        return "int8" if supports_comfy_kitchen_int8_attention(device) else "efficient"
    return mode


def sm75_gemm_chunk_rows() -> int:
    """Row chunk size for ``torch._int_mm`` + Triton epilogue on SM75 (bounds int32 scratch)."""
    raw = os.environ.get("ORBITQUANT_SM75_GEMM_CHUNK", "").strip()
    if not raw:
        return 2048
    value = int(raw)
    if value < 64:
        raise ValueError(f"ORBITQUANT_SM75_GEMM_CHUNK must be >= 64, got {value}")
    return value


def cast_bf16_module_to_fp16(
    module: torch.nn.Module,
    *,
    keep_fp32_names: tuple[str, ...] = ("row_norms", "scales", "scale_factor"),
) -> dict[str, int]:
    """Convert BF16 parameters/buffers in ``module`` to native FP16 for SM75 Turing GPUs.

    Quantized integer weights (``uint8``/``int8``/``int32``) and FP32 tensors are untouched.
    Scale/norm metadata matching ``keep_fp32_names`` is promoted to FP32 instead of FP16 to
    avoid dynamic-range loss.
    """
    converted_fp16 = 0
    promoted_fp32 = 0

    def _should_keep_fp32(full_name: str) -> bool:
        leaf = full_name.rsplit(".", 1)[-1]
        return leaf in keep_fp32_names

    for mod_name, sub in module.named_modules():
        for pname, param in list(sub._parameters.items()):
            if param is None or param.dtype != torch.bfloat16:
                continue
            full = f"{mod_name}.{pname}" if mod_name else pname
            if _should_keep_fp32(full):
                sub._parameters[pname] = torch.nn.Parameter(
                    param.data.to(torch.float32), requires_grad=param.requires_grad
                )
                promoted_fp32 += 1
            else:
                sub._parameters[pname] = torch.nn.Parameter(
                    param.data.to(torch.float16), requires_grad=param.requires_grad
                )
                converted_fp16 += 1
        for bname, buf in list(sub._buffers.items()):
            if buf is None or buf.dtype != torch.bfloat16:
                continue
            full = f"{mod_name}.{bname}" if mod_name else bname
            if _should_keep_fp32(full):
                sub._buffers[bname] = buf.to(torch.float32)
                promoted_fp32 += 1
            else:
                sub._buffers[bname] = buf.to(torch.float16)
                converted_fp16 += 1
    return {"fp16": converted_fp16, "fp32": promoted_fp32}

