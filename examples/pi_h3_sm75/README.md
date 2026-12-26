# pi-H3 OrbitQuant W4A8 on RTX 2080 Ti 22GB (SM75 / Turing)

This example runs `WaveCut/pi-H3-OrbitQuant-W4A8` (`Lakonik/pi-H3` 2-step / 4-step DWD) on
Turing SM75 GPUs such as the 22 GB modded RTX 2080 Ti.

## What Changed for SM75

1. **INT8 GEMM (`src/orbitquant/kernels/triton_int8_gemm.py`)**:
   Triton 3.x fails to lower `tl.dot(int8, int8, out_dtype=int32)` on `sm_75`. On pre-Ampere
   CUDA GPUs, OrbitQuant now routes fused W4A8/W8A8 linear projections through chunked
   cuBLASLt INT8 Tensor Core GEMM (`torch._int_mm`, default 2048 rows/chunk with automatic
   padding for `M <= 16`) followed by fused `sm_75`-compiled Triton epilogues (`PLAIN`,
   `SWIGLU`, `RESIDUAL_GATE`, `GELU_TANH`, `GELU_ERF`, `SIGMOID_TAIL`, `SITU`).
2. **FP16 Native Dataflow (`triton_activation.py`, `fused/runtime.py`, `fused/families/minimax_h3.py`)**:
   Turing has no native BF16 tensor cores or BF16 ALU conversions. All prologue/RoPE/postnorm
   Triton kernels and `FusedLinear` / `MiniMax-H3` fused blocks now operate natively in FP16
   with FP32 internal reductions and FP16 overflow clamping, while keeping SM80+ BF16 paths
   untouched.
3. **SM75 Attention (`triton_attention.py`, `fused/runtime.py`)**:
   Replaces Triton INT8 attention and unsupported FlashAttention v2/v3 SDPA with CUTLASS
   Memory-Efficient FP16 SDPA (`SDPBackend.EFFICIENT_ATTENTION`, default) or an SM75-safe
   FP16 Tensor Core Triton FlashAttention kernel (`<= 48 KiB` shared memory, `V_LIMIT`
   per-head power-of-two scaling against FP16 overflow).
4. **22 GB Resident DiT (`h3video_runtime_sm75.py`)**:
   When VRAM >= 18 GiB, keeps the entire 11.4 GB W4A8 DiT resident on the GPU with zero
   per-block PCIe offloading, while chunking `dwd_pixel_refiner` (and optionally DiT FFN via
   `--ffn-chunk`).

## Quick Start on the 2080 Ti Server

```bash
pip install -e /path/to/OrbitQuant

python examples/pi_h3_sm75/h3video_runtime_sm75.py \
  --bundle /path/to/pi-H3-OrbitQuant-W4A8 \
  --condition /path/to/condition.safetensors \
  --audio-vae /path/to/minimax_h3_audio_vae_fp32.safetensors \
  --audio-vae-config /path/to/audio_vae_config.json \
  --steps 2 --width 832 --height 480 --frames 124 \
  --out output_sm75_2step.mp4
```

### Tuning Environment Variables

| Env Var | Default | Meaning |
| --- | --- | --- |
| `ORBITQUANT_SM75_ATTN` | `efficient` | `efficient` (CUTLASS FP16 SDPA), `triton_fp16` (SM75 Triton FP16 FlashAttn), or `sdpa` |
| `ORBITQUANT_SM75_GEMM_CHUNK` | `2048` | Row chunk for `torch._int_mm` (`int32` scratch = `chunk * N * 4B`) |
| `ORBITQUANT_H3_FFN_CHUNK` | `0` | Optional DiT FFN row chunk (set `4096` for 10s / 768x1024 / multi-ref) |
| `ORBITQUANT_FORCE_SM75` | `0` | Set `1` on SM80+ GPUs to exercise and test all SM75 dispatch paths |
