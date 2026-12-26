"""Offline sm_75 PTX compilation and numerical equivalence tests for pi-H3 on Turing (RTX 2080 Ti)."""

from __future__ import annotations

import os
import types

try:
    import pytest
except ImportError:  # pragma: no cover - allow running standalone without pytest
    pytest = None

import torch
from torch import nn

from orbitquant.fused.families import minimax_h3
from orbitquant.fused.groups import PackedGroup
from orbitquant.fused.runtime import FusedRuntime
from orbitquant.kernels import sm75
from orbitquant.kernels import triton_activation as act
from orbitquant.kernels import triton_attention as attn
from orbitquant.kernels import triton_int8_gemm as gemm

DEFAULT_SM75_SMEM_LIMIT = 48 * 1024


def _compile_sm75(fn, signature: dict[str, str], constexprs: dict[str, object], warps: int, stages: int):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    target = GPUTarget("cuda", 75, 32)
    return triton_compile(
        ASTSource(fn=fn, signature=signature, constexprs=constexprs),
        target=target,
        options={"num_warps": warps, "num_stages": stages},
    )


def test_sm75_offline_ptx_compilation_and_shared_memory():
    """Every Triton kernel invoked by the SM75 pi-H3 path must compile for sm_75 within 48 KiB smem."""
    cases = [
        (
            "decode_w4",
            act._decode_w4_kernel,
            {"packed_ptr": "*u8", "codes_ptr": "*i8", "out_ptr": "*i8", "total_bytes": "i32"},
            {"BLOCK": 1024},
            4,
            1,
        ),
        (
            "prologue_fp16_5376",
            act._prologue_kernel,
            {
                "x_ptr": "*fp16",
                "x2_ptr": "*fp16",
                "w_ptr": "*fp16",
                "scale_ptr": "*fp16",
                "shift_ptr": "*fp16",
                "index_ptr": "*i32",
                "y_ptr": "*fp16",
                "norms_ptr": "*fp32",
                "x_stride": "i64",
                "x2_stride": "i64",
                "mod_stride": "i64",
                "rms_eps": "fp32",
            },
            {
                "D": 5376,
                "DP2": 8192,
                "MULTIPLY": False,
                "NORM": 5,
                "MOD": 1,
                "ROW_INDEXED": True,
                "STORE_Y": True,
                "USE_FP16": True,
            },
            8,
            1,
        ),
        (
            "rpbh_absmax_fp16_5376_pre",
            act._rpbh_absmax_int8_kernel,
            {
                "y_ptr": "*fp16",
                "perm_ptr": "*i32",
                "signs_ptr": "*i8",
                "pre_perm_ptr": "*i32",
                "pre_signs_ptr": "*i8",
                "q_ptr": "*i8",
                "scale_ptr": "*fp32",
                "y_stride": "i64",
                "inv_sqrt_block": "fp32",
                "pre_inv_sqrt_block": "fp32",
            },
            {
                "D": 5376,
                "DP2": 8192,
                "STAGES": 8,
                "PRE_STAGES": 8,
                "CHUNKS": 1,
                "PRE": True,
                "GATHER": True,
            },
            4,
            1,
        ),
        (
            "rpbh_absmax_fp16_14336_pre",
            act._rpbh_absmax_int8_kernel,
            {
                "y_ptr": "*fp16",
                "perm_ptr": "*i32",
                "signs_ptr": "*i8",
                "pre_perm_ptr": "*i32",
                "pre_signs_ptr": "*i8",
                "q_ptr": "*i8",
                "scale_ptr": "*fp32",
                "y_stride": "i64",
                "inv_sqrt_block": "fp32",
                "pre_inv_sqrt_block": "fp32",
            },
            {
                "D": 14336,
                "DP2": 16384,
                "STAGES": 8,
                "PRE_STAGES": 8,
                "CHUNKS": 1,
                "PRE": True,
                "GATHER": True,
            },
            4,
            1,
        ),
        (
            "qk_norm_rope_fp16",
            act._qk_norm_rope_kernel,
            {
                "src_ptr": "*fp16",
                "src_stride": "i64",
                "out_ptr": "*fp16",
                "out_row_stride": "i64",
                "out_head_stride": "i64",
                "w_ptr": "*fp16",
                "cos_ptr": "*fp32",
                "sin_ptr": "*fp32",
                "rope_stride": "i64",
                "rms_eps": "fp32",
            },
            {
                "HEADS": 56,
                "HEAD_DIM": 128,
                "OUT_DIM": 128,
                "DP2": 128,
                "ROT": 96,
                "WEIGHT": 3,
                "STYLE": 1,
                "ROPE_BF16": False,
                "USE_FP16": True,
            },
            1,
            1,
        ),
        (
            "int32_epilogue_swiglu_fp16",
            gemm._int32_epilogue_paired_kernel,
            {
                "acc_ptr": "*i32",
                "out_ptr": "*fp16",
                "a_scale_ptr": "*fp32",
                "b_scale_ptr": "*fp32",
                "bias_ptr": "*fp16",
                "M": "i32",
                "N": "i32",
                "stride_am": "i64",
                "stride_om": "i64",
                "col_offset": "i32",
                "alpha": "fp32",
            },
            {
                "HAS_BIAS": False,
                "SCALE_MODE": 0,
                "EPILOGUE": 1,
                "USE_FP16": True,
                "BLOCK_M": 32,
                "HALF_CHUNK": 128,
            },
            4,
            1,
        ),
        (
            "int32_epilogue_resgate_fp16",
            gemm._int32_epilogue_plain_kernel,
            {
                "acc_ptr": "*i32",
                "out_ptr": "*fp16",
                "a_scale_ptr": "*fp32",
                "b_scale_ptr": "*fp32",
                "bias_ptr": "*fp16",
                "res_ptr": "*fp16",
                "gate_ptr": "*fp16",
                "gate_index_ptr": "*i32",
                "M": "i32",
                "N": "i32",
                "stride_am": "i64",
                "stride_om": "i64",
                "col_offset": "i32",
                "gate_stride": "i64",
                "alpha": "fp32",
                "sig_from": "i32",
            },
            {
                "HAS_BIAS": False,
                "SCALE_MODE": 0,
                "EPILOGUE": 2,
                "GATE_INDEXED": True,
                "USE_FP16": True,
                "BLOCK_M": 32,
                "BLOCK_N": 128,
            },
            4,
            1,
        ),
        (
            "fp16_attn_sm75_d128",
            attn._fp16_attention_sm75_kernel,
            {
                "q_ptr": "*fp16",
                "k_ptr": "*fp16",
                "v_ptr": "*fp16",
                "v_scale_ptr": "*fp32",
                "o_ptr": "*fp16",
                "seq": "i32",
                "seq_kv": "i32",
                "stride_qr": "i64",
                "stride_qh": "i64",
                "stride_kr": "i64",
                "stride_kh": "i64",
                "stride_vr": "i64",
                "stride_vh": "i64",
                "stride_or": "i64",
                "stride_oh": "i64",
                "qk_scale": "fp32",
            },
            {"GROUPS": 1, "D": 128, "BLOCK_M": 64, "BLOCK_N": 32},
            4,
            1,
        ),
    ]
    for name, fn, sig, consts, warps, stages in cases:
        compiled = _compile_sm75(fn, sig, consts, warps, stages)
        assert compiled.metadata.shared <= DEFAULT_SM75_SMEM_LIMIT, (
            f"{name} smem {compiled.metadata.shared} exceeds 48 KiB default SM75 limit"
        )


def _mark_cuda(fn):
    return pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")(fn) if pytest else fn


def _mark_parametrize(name, values):
    return pytest.mark.parametrize(name, values) if pytest else (lambda fn: fn)


@_mark_cuda
@_mark_parametrize("rows", [1, 7, 16, 17, 256, 2305])
def test_sm75_int8_gemm_epilogues_match_fp32_reference(monkeypatch, rows):
    monkeypatch.setenv("ORBITQUANT_FORCE_SM75", "1")
    monkeypatch.setenv("ORBITQUANT_SM75_GEMM_CHUNK", "1024")
    torch.manual_seed(42 + rows)
    dev = torch.device("cuda")
    k, n = 512, 512
    a = torch.randint(-64, 64, (rows, k), device=dev, dtype=torch.int8)
    b = torch.randint(-64, 64, (n, k), device=dev, dtype=torch.int8)
    a_s = torch.rand(rows, device=dev, dtype=torch.float32) * 0.04 + 0.01
    b_s = torch.rand(n, device=dev, dtype=torch.float32) * 0.04 + 0.01
    bias = torch.randn(n, device=dev, dtype=torch.float16) * 0.1
    ref_y = (a.float() @ b.float().T) * a_s[:, None] * b_s[None, :] * 0.25 + bias.float()[None, :]

    out_plain = gemm.matmul_int8_scaled_with_triton(
        a, b, a_s, b_s, alpha=0.25, bias=bias, output_dtype=torch.float16
    )
    assert out_plain.dtype == torch.float16
    assert torch.isfinite(out_plain).all()
    assert ((out_plain.float() - ref_y).norm() / ref_y.norm()).item() < 1e-3

    chunks = ref_y.reshape(rows, -1, 2, gemm.SWIGLU_INTERLEAVE)
    ref_sw = (torch.nn.functional.silu(chunks[:, :, 0]) * chunks[:, :, 1]).reshape(rows, n // 2)
    out_sw = gemm.matmul_int8_scaled_with_triton(
        a,
        b,
        a_s,
        b_s,
        alpha=0.25,
        bias=bias,
        output_dtype=torch.float16,
        epilogue=gemm.EPILOGUE_SWIGLU,
    )
    assert out_sw.shape == (rows, n // 2)
    assert torch.isfinite(out_sw).all()
    assert ((out_sw.float() - ref_sw).norm() / ref_sw.norm()).item() < 1e-3

    res = torch.randn(rows, n, device=dev, dtype=torch.float16)
    gate_tbl = torch.randn(6, n, device=dev, dtype=torch.float16) * 0.2
    gidx = torch.randint(0, 6, (rows,), device=dev, dtype=torch.int32)
    ref_rg = res.float() + gate_tbl[gidx].float() * ref_y
    out_rg = res.clone()
    gemm.matmul_int8_scaled_with_triton(
        a,
        b,
        a_s,
        b_s,
        alpha=0.25,
        bias=bias,
        epilogue=gemm.EPILOGUE_RESIDUAL_GATE,
        residual=out_rg,
        gate=gate_tbl,
        gate_index=gidx,
        out=out_rg,
    )
    assert torch.isfinite(out_rg).all()
    assert ((out_rg.float() - ref_rg).norm() / ref_rg.norm()).item() < 1e-3


@_mark_cuda
@_mark_parametrize("mode", ["int8", "efficient", "triton_fp16"])
def test_sm75_attention_handles_large_values_and_matches_sdpa(monkeypatch, mode):
    monkeypatch.setenv("ORBITQUANT_FORCE_SM75", "1")
    monkeypatch.setenv("ORBITQUANT_SM75_ATTN", mode)
    torch.manual_seed(7)
    dev = torch.device("cuda")
    q = torch.randn(1, 197, 8, 128, device=dev, dtype=torch.float16) * 0.5
    k = torch.randn(1, 197, 8, 128, device=dev, dtype=torch.float16) * 0.5
    v = torch.randn(1, 197, 8, 128, device=dev, dtype=torch.float16) * 0.5
    v[:, :, 0, :] *= 2000.0
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(1, 2), k.float().transpose(1, 2), v.float().transpose(1, 2)
    ).transpose(1, 2)
    out = attn.int8_attention_with_triton(q, k, v)
    assert out.dtype == torch.float16
    assert torch.isfinite(out).all()
    tol = 3e-2 if (mode == "int8" and sm75.supports_comfy_kitchen_int8_attention(dev)) else 2e-3
    assert ((out.float() - ref).norm() / ref.norm()).item() < tol


def test_cast_bf16_module_to_fp16_preserves_quant_and_promotes_scales():
    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.packed = nn.Parameter(torch.randint(0, 255, (16, 16), dtype=torch.uint8), requires_grad=False)
            self.row_norms = nn.Parameter(torch.ones(16, dtype=torch.bfloat16), requires_grad=False)
            self.linear_w = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16), requires_grad=False)
            self.fp32_buf = nn.Buffer(torch.ones(16, dtype=torch.float32))
            self.bf16_buf = nn.Buffer(torch.ones(16, dtype=torch.bfloat16))

    m = Dummy()
    stats = sm75.cast_bf16_module_to_fp16(m)
    assert stats == {"fp16": 2, "fp32": 1}
    assert m.packed.dtype == torch.uint8
    assert m.row_norms.dtype == torch.float32
    assert m.linear_w.dtype == torch.float16
    assert m.fp32_buf.dtype == torch.float32
    assert m.bf16_buf.dtype == torch.float16


@_mark_cuda
def test_sm75_minimax_h3_fused_block_end_to_end_and_ffn_chunk(monkeypatch):
    """Run a synthetic MiniMax-H3 fused W4A8 block under forced SM75 and compare vs native SM80+."""
    torch.manual_seed(123)
    dev = torch.device("cuda")
    seq, dim, heads, head_dim, ffn = 96, 512, 4, 128, 1024
    inner = heads * head_dim

    def make_packed(out_f, in_f):
        packed = torch.randint(0, 256, (out_f, in_f // 2), device=dev, dtype=torch.uint8)
        norms = torch.rand(out_f, device=dev, dtype=torch.float32) * 0.05 + 0.01
        return PackedGroup(
            packed,
            norms,
            None,
            in_features=in_f,
            segments=((out_f, 4),),
            activation_bits=8,
            codebook_version=3,
        )

    class FakeAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.heads = heads
            self.head_dim = head_dim
            self.norm_q = nn.RMSNorm(head_dim, eps=1e-5).to(dev, torch.float16)
            self.norm_k = nn.RMSNorm(head_dim, eps=1e-5).to(dev, torch.float16)

    class FakeBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = nn.RMSNorm(dim, eps=1e-5).to(dev, torch.float16)
            self.norm2 = nn.RMSNorm(dim, eps=1e-5).to(dev, torch.float16)
            self.attn = FakeAttn()
            self.mods = [torch.randn(3, dim, device=dev, dtype=torch.float16) * 0.1 for _ in range(6)]
            self.oq_fused = nn.ModuleDict(
                {
                    "qkv": make_packed(3 * inner, dim),
                    "out": make_packed(dim, inner),
                    "ff_in": make_packed(2 * ffn, dim),
                    "ff_out": make_packed(dim, ffn),
                }
            )
            self.oq_int8_attention = True

        def adaln_proj(self, _temb):
            return tuple(self.mods)

    block = FakeBlock()
    block.oq_runtime = FusedRuntime(
        rotation_seed=0,
        block_size="paper",
        codebook_version=3,
        activation_eps=1e-10,
        attention="int8",
        rotation_rounds="auto",
    )
    block.forward = types.MethodType(minimax_h3._forward, block)

    x = torch.randn(1, seq, dim, device=dev, dtype=torch.float16) * 0.5
    adaln_idx = torch.randint(0, 3, (seq,), device=dev, dtype=torch.int32)
    angles = torch.randn(seq, 96, device=dev, dtype=torch.float32) * 0.1
    rotary = (torch.cos(angles), torch.sin(angles))

    # Reference on native GPU path (or SM75 unchunked)
    monkeypatch.setenv("ORBITQUANT_FORCE_SM75", "1")
    monkeypatch.setenv("ORBITQUANT_SM75_ATTN", "efficient")
    monkeypatch.setenv("ORBITQUANT_H3_FFN_CHUNK", "0")
    out_sm75_eff = block(x, None, adaln_idx, rotary)
    assert out_sm75_eff.shape == x.shape
    assert out_sm75_eff.dtype == torch.float16
    assert torch.isfinite(out_sm75_eff).all()

    # Check FFN chunking matches unchunked SM75
    monkeypatch.setenv("ORBITQUANT_H3_FFN_CHUNK", "32")
    out_sm75_chunk = block(x, None, adaln_idx, rotary)
    rel_chunk = ((out_sm75_chunk.float() - out_sm75_eff.float()).norm() / out_sm75_eff.float().norm()).item()
    assert rel_chunk < 1e-3

    # Check Triton FP16 attention matches CUTLASS efficient attention
    monkeypatch.setenv("ORBITQUANT_H3_FFN_CHUNK", "0")
    monkeypatch.setenv("ORBITQUANT_SM75_ATTN", "triton_fp16")
    out_sm75_triton = block(x, None, adaln_idx, rotary)
    rel_attn = ((out_sm75_triton.float() - out_sm75_eff.float()).norm() / out_sm75_eff.float().norm()).item()
    assert rel_attn < 2e-3

    # Also compare against SM80+ native Triton INT8 path if running on SM80+
    if torch.cuda.get_device_capability(dev) >= (8, 0):
        monkeypatch.setenv("ORBITQUANT_FORCE_SM75", "0")
        block.oq_runtime = FusedRuntime(
            rotation_seed=0,
            block_size="paper",
            codebook_version=3,
            activation_eps=1e-10,
            attention="int8",
            rotation_rounds="auto",
        )
        out_native = block(x.to(torch.bfloat16), None, adaln_idx, rotary)
        rel_native = ((out_sm75_eff.float() - out_native.float()).norm() / out_native.float().norm()).item()
        assert rel_native < 3e-2, f"SM75 FP16+cuBLASLt vs SM80+ BF16+Triton rel_l2 too high: {rel_native}"


class _SimpleMonkeyPatch:
    def __init__(self):
        self._saved: dict[str, str | None] = {}

    def setenv(self, key: str, value: str) -> None:
        if key not in self._saved:
            self._saved[key] = os.environ.get(key)
        os.environ[key] = value

    def undo(self) -> None:
        for key, prev in self._saved.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev
        self._saved.clear()


if __name__ == "__main__":
    print("[1/5] test_sm75_offline_ptx_compilation_and_shared_memory ...", flush=True)
    test_sm75_offline_ptx_compilation_and_shared_memory()
    print("  PASS", flush=True)

    print("[2/5] test_cast_bf16_module_to_fp16_preserves_quant_and_promotes_scales ...", flush=True)
    test_cast_bf16_module_to_fp16_preserves_quant_and_promotes_scales()
    print("  PASS", flush=True)

    if torch.cuda.is_available():
        mp = _SimpleMonkeyPatch()
        try:
            print("[3/5] test_sm75_int8_gemm_epilogues_match_fp32_reference ...", flush=True)
            for r in (1, 7, 16, 17, 256, 2305):
                test_sm75_int8_gemm_epilogues_match_fp32_reference(mp, r)
            print("  PASS", flush=True)

            print("[4/5] test_sm75_attention_handles_large_values_and_matches_sdpa ...", flush=True)
            for m in ("int8", "efficient", "triton_fp16"):
                test_sm75_attention_handles_large_values_and_matches_sdpa(mp, m)
            print("  PASS", flush=True)

            print("[5/5] test_sm75_minimax_h3_fused_block_end_to_end_and_ffn_chunk ...", flush=True)
            test_sm75_minimax_h3_fused_block_end_to_end_and_ffn_chunk(mp)
            print("  PASS", flush=True)
        finally:
            mp.undo()
    print("ALL SM75 PI-H3 SELF-TESTS PASSED", flush=True)
