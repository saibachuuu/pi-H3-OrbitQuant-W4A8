"""Staged safety & performance probe for modded RTX 2080 Ti 22GB (SM75).

Runs incremental, low-risk tests with live GPU telemetry (VRAM / Temp / Power) so we can
isolate whether any crash is caused by:
  1. A specific kernel (W4 decode, RPBH activation quant, cuBLASLt INT8 GEMM, FP16 attention);
  2. Long-sequence peak load / WDDM TDR (e.g. 56-head full attention vs head-chunked);
  3. High-address VRAM instability on modded 22GB GDDR6 modules;
  4. Thermal / power spike during continuous 50-block execution.

Usage:
  python examples/pi_h3_sm75/probe_sm75_load.py --stages ops,block,vram --seq 16384
"""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
_DEPS_DIR = _REPO_ROOT / ".deps"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if _DEPS_DIR.is_dir() and str(_DEPS_DIR) not in sys.path:
    sys.path.insert(0, str(_DEPS_DIR))
if os.name == "nt" and _DEPS_DIR.is_dir():
    _tcc = _DEPS_DIR / "triton" / "runtime" / "tcc" / "tcc.exe"
    if _tcc.is_file() and not os.environ.get("CC"):
        os.environ["CC"] = str(_tcc)
    _py312_dev = _DEPS_DIR / "py312_dev"
    if (_py312_dev / "include" / "patchlevel.h").is_file():
        _orig_get_paths = sysconfig.get_paths

        def _patched_get_paths(*args, **kwargs):
            paths = dict(_orig_get_paths(*args, **kwargs))
            paths["include"] = str(_py312_dev / "include")
            paths["platinclude"] = str(_py312_dev / "include")
            return paths

        sysconfig.get_paths = _patched_get_paths
        if (_py312_dev / "libs").is_dir():
            try:
                import triton.windows_utils as _twu

                _twu.find_python = lambda: [str(_py312_dev / "libs")]
            except Exception:
                pass
    if not os.environ.get("TRITON_CACHE_DIR"):
        os.environ["TRITON_CACHE_DIR"] = str(_REPO_ROOT / ".triton_cache")

import torch
from torch import nn


def gpu_telemetry() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,power.draw,power.limit,clocks.gr,clocks.mem,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return (
            f"temp={parts[0]}C power={parts[1]}/{parts[2]}W "
            f"clk={parts[3]}/{parts[4]}MHz vram={parts[5]}/{parts[6]}MiB"
        )
    except Exception as exc:
        return f"telemetry_err={exc}"


def log(msg: str, log_fp=None) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if log_fp is not None:
        log_fp.write(line + "\n")
        log_fp.flush()
        os.fsync(log_fp.fileno())


def timed_cuda(fn, *, warmup: int = 1, iters: int = 3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


@torch.inference_mode()
def probe_ops(seq: int, log_fp) -> None:
    from orbitquant.kernels import triton_activation as act
    from orbitquant.kernels import triton_attention as attn
    from orbitquant.kernels import triton_int8_gemm as gemm
    from orbitquant.rotations import get_rpbh_rotation

    device = torch.device("cuda", 0)
    log(f"=== STAGE 1: Single-op micro-probes (seq={seq}) | {gpu_telemetry()} ===", log_fp)

    # 1a. W4 decode of largest H3 group (ff_in: 28672 x 5376)
    packed = torch.randint(0, 256, (28672, 5376 // 2), device=device, dtype=torch.uint8)
    cb = torch.linspace(-127, 127, 16, device=device).round().to(torch.int8)
    ws = torch.empty(28672 * 5376, device=device, dtype=torch.int8)
    ms = timed_cuda(lambda: act.decode_w4_to_int8_with_triton(packed, cb, 28672, 5376, out=ws))
    log(f"  [1a] decode_w4 (28672x5376): {ms:.2f} ms | {gpu_telemetry()}", log_fp)
    del packed, cb

    # 1b. RPBH absmax INT8 quant (dim=5376 and dim=14336 chunk=4096)
    for dim, rows in ((5376, seq), (14336, min(seq, 4096))):
        rot = get_rpbh_rotation(dim=dim, seed=0, block_size="paper")
        q = act.ActivationQuantizer(rot, None, 1e-10, device)
        x = torch.randn((rows, dim), device=device, dtype=torch.float16)
        ms = timed_cuda(lambda: q(x))
        log(f"  [1b] rpbh_absmax ({rows}x{dim}): {ms:.2f} ms | {gpu_telemetry()}", log_fp)
        del q, x

    # 1c. SM75 cuBLASLt INT8 GEMM + epilogue (QKV 21504x5376, FFN_in 28672x5376 chunk=4096)
    for label, rows, k, n, ep in (
        ("qkv_plain", seq, 5376, 21504, gemm.EPILOGUE_PLAIN),
        ("ff_in_swiglu_c4096", min(seq, 4096), 5376, 28672, gemm.EPILOGUE_SWIGLU),
        ("ff_out_plain_c4096", min(seq, 4096), 14336, 5376, gemm.EPILOGUE_PLAIN),
    ):
        a = torch.randint(-64, 64, (rows, k), device=device, dtype=torch.int8)
        b = ws[: n * k].view(n, k)
        b.random_(-64, 64)
        a_s = torch.full((rows,), 0.01, device=device, dtype=torch.float32)
        b_s = torch.full((n,), 0.01, device=device, dtype=torch.float32)
        ms = timed_cuda(
            lambda: gemm.matmul_int8_scaled_with_triton(
                a, b, a_s, b_s, epilogue=ep, output_dtype=torch.float16
            ),
            warmup=1,
            iters=2,
        )
        log(f"  [1c] gemm {label} ({rows}x{k}->{n}): {ms:.2f} ms | {gpu_telemetry()}", log_fp)
        del a, a_s, b_s
    del ws
    torch.cuda.empty_cache()

    # 1d. SM75 Attention: compare head chunks safely (smallest chunk first!)
    q = torch.randn((1, seq, 56, 128), device=device, dtype=torch.float16)
    k = torch.randn((1, seq, 56, 128), device=device, dtype=torch.float16)
    v = torch.randn((1, seq, 56, 128), device=device, dtype=torch.float16)
    attn_cases = [("efficient", 14), ("efficient", 56)]
    if attn.supports_comfy_kitchen_int8_attention(device):
        attn_cases = [("int8", 14), ("int8", 56)] + attn_cases
    if os.environ.get("ORBITQUANT_PROBE_TRITON_FP16", "").strip() in {"1", "true", "yes"}:
        attn_cases.append(("triton_fp16", 14))
    for mode, hc in attn_cases:
        os.environ["ORBITQUANT_SM75_ATTN_HEAD_CHUNK"] = str(hc)
        log(f"  [1d] testing attn mode={mode} head_chunk={hc} seq={seq} ...", log_fp)
        ms = timed_cuda(lambda: attn.sm75_attention(q, k, v, mode=mode), warmup=1, iters=2)
        log(f"  [1d] attn mode={mode} hc={hc}: {ms:.2f} ms | {gpu_telemetry()}", log_fp)
    del q, k, v
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def probe_single_block(seqs: list[int], log_fp) -> None:
    from orbitquant.config import OrbitQuantConfig
    from orbitquant.fused import finalize, prepare_skeleton
    from orbitquant.kernels.sm75 import cast_bf16_module_to_fp16
    from orbitquant.layers import OrbitQuantLinear

    device = torch.device("cuda", 0)
    log(f"=== STAGE 2: Full-width synthetic MiniMax-H3 block ladder | {gpu_telemetry()} ===", log_fp)

    class _DummyRMSNorm(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float16))
            self.eps = 1e-5

    class _DummyAdaLN(nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.linear = nn.Linear(hidden, 6 * hidden, dtype=torch.float16)

        def forward(self, temb):
            return self.linear(temb).chunk(6, dim=-1)

    class _DummyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.heads = 56
            self.head_dim = 128
            inner = 56 * 128
            self.norm_q = _DummyRMSNorm(128)
            self.norm_k = _DummyRMSNorm(128)
            self.to_q = nn.Linear(5376, inner, bias=False, dtype=torch.float16)
            self.to_k = nn.Linear(5376, inner, bias=False, dtype=torch.float16)
            self.to_v = nn.Linear(5376, inner, bias=False, dtype=torch.float16)
            self.to_out = nn.ModuleList([nn.Linear(inner, 5376, bias=False, dtype=torch.float16)])

    class _DummyFF(nn.Module):
        def __init__(self):
            super().__init__()
            p = nn.Module()
            p.proj = nn.Linear(5376, 28672, bias=False, dtype=torch.float16)
            self.net = nn.ModuleList([p, nn.Identity(), nn.Linear(14336, 5376, bias=False, dtype=torch.float16)])

    class _DummyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = _DummyRMSNorm(5376)
            self.norm2 = _DummyRMSNorm(5376)
            self.adaln_proj = _DummyAdaLN(5376)
            self.attn = _DummyAttn()
            self.ff = _DummyFF()

    class MiniMaxH3Transformer3DModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = nn.ModuleList([_DummyBlock()])

    cfg = OrbitQuantConfig(
        weight_bits=4,
        activation_bits=8,
        rotation="rpbh",
        rotation_seed=0,
        block_size="paper",
        rotation_rounds="auto",
        codebook="lloyd_max",
        codebook_version=3,
        activation_quantizer="absmax_int8",
        runtime_mode="auto_fused",
    )
    model = MiniMaxH3Transformer3DModel()
    b0 = model.transformer_blocks[0]
    for parent, attr in (
        (b0.attn, "to_q"),
        (b0.attn, "to_k"),
        (b0.attn, "to_v"),
        (b0.attn.to_out, "0"),
        (b0.ff.net[0], "proj"),
        (b0.ff.net, "2"),
    ):
        lin = parent[int(attr)] if attr.isdigit() else getattr(parent, attr)
        oq = OrbitQuantLinear.empty_from_linear(lin, config=cfg, module_name=attr)
        oq.packed_weight_indices = nn.Parameter(
            torch.randint(0, 256, oq.packed_weight_indices.shape, dtype=torch.uint8),
            requires_grad=False,
        )
        oq.row_norms = nn.Parameter(
            torch.full(oq.row_norms.shape, 0.02, dtype=torch.float32),
            requires_grad=False,
        )
        if attr.isdigit():
            parent[int(attr)] = oq
        else:
            setattr(parent, attr, oq)
    from orbitquant.kernels.sm75 import sm75_attention_mode
    model.quantization_config = cfg
    blk_attn = sm75_attention_mode(device)
    prepare_skeleton(model, {"family": "minimax_h3", "version": 1, "dense": "int8"}, attention=blk_attn, config=cfg)
    finalize(model)
    cast_bf16_module_to_fp16(model)
    model.to(device).eval()

    os.environ["ORBITQUANT_H3_FFN_CHUNK"] = "4096"
    os.environ["ORBITQUANT_SM75_ATTN_HEAD_CHUNK"] = "14"

    for seq in seqs:
        torch.cuda.reset_peak_memory_stats(device)
        h = torch.randn((1, seq, 5376), device=device, dtype=torch.float16) * 0.1
        temb = torch.randn((3, 5376), device=device, dtype=torch.float16) * 0.1
        idx = torch.zeros((seq,), device=device, dtype=torch.int32)
        cos = torch.ones((seq, 96), device=device, dtype=torch.float32)
        sin = torch.zeros((seq, 96), device=device, dtype=torch.float32)
        ms = timed_cuda(lambda: model.transformer_blocks[0](h, temb, idx, (cos, sin)), warmup=1, iters=3)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        est_4step_s = (ms * 50 * 4) / 1000.0
        log(
            f"  [2] seq={seq:5d}: {ms:7.1f} ms/block -> est 50blk x 4step = {est_4step_s:5.1f}s "
            f"| peak_alloc={peak_mb:.0f} MiB | {gpu_telemetry()}",
            log_fp,
        )
        del h, temb, idx, cos, sin
        torch.cuda.empty_cache()

    del model
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def probe_vram_ladder(max_gib: int, log_fp) -> None:
    device = torch.device("cuda", 0)
    log(f"=== STAGE 3: Modded 22GB VRAM integrity ladder (up to {max_gib} GiB) | {gpu_telemetry()} ===", log_fp)
    chunks: list[torch.Tensor] = []
    try:
        for gib in range(2, max_gib + 1, 2):
            # Allocate 2 GiB chunk (512M int32) and verify write/readback pattern.
            t = torch.empty((512 * 1024 * 1024,), device=device, dtype=torch.int32)
            pat = 0x13572468 ^ gib
            t.fill_(pat)
            torch.cuda.synchronize()
            ok = bool((t[::65536] == pat).all().item())
            chunks.append(t)
            log(f"  [3] allocated {gib:2d} GiB: readback_ok={ok} | {gpu_telemetry()}", log_fp)
            if not ok:
                log("  [3] ERROR: VRAM corruption detected!", log_fp)
                break
    finally:
        chunks.clear()
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description="Staged safety & performance probe for RTX 2080 Ti 22GB")
    ap.add_argument("--stages", default="ops,block,vram", help="Comma-separated: ops,block,vram")
    ap.add_argument("--seq", type=int, default=8192, help="Target sequence length for ops probe")
    ap.add_argument("--block-seqs", default="2048,4096,8192", help="Comma-separated seqs for single-block ladder")
    ap.add_argument("--max-vram-gib", type=int, default=18, help="Max GiB for VRAM ladder probe")
    ap.add_argument("--log", type=Path, default=_REPO_ROOT / "probe_sm75.log")
    args = ap.parse_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    with args.log.open("w", encoding="utf-8") as fp:
        log(
            f"GPU={torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)} "
            f"total={torch.cuda.get_device_properties(0).total_memory / (1<<30):.2f} GiB",
            fp,
        )
        if "ops" in stages:
            probe_ops(args.seq, fp)
        if "block" in stages:
            b_seqs = [int(x.strip()) for x in args.block_seqs.split(",") if x.strip()]
            probe_single_block(b_seqs, fp)
        if "vram" in stages:
            probe_vram_ladder(args.max_vram_gib, fp)
        log("PROBE COMPLETE", fp)


if __name__ == "__main__":
    main()
