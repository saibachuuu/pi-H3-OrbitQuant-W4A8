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
| `ORBITQUANT_H3_FFN_CHUNK` | `4096` (SM75) | DiT FFN row chunk (defaults to `4096` on SM75 to cap VRAM spikes) |
| `ORBITQUANT_SM75_ATTN_HEAD_CHUNK` | `14` (`seq>=8192`) | Attention head chunk to shorten kernels & prevent Windows WDDM TDR |
| `ORBITQUANT_FORCE_SM75` | `0` | Set `1` on SM80+ GPUs to exercise and test all SM75 dispatch paths |

## Background HTTP API Server

Start the resident background server (Windows PowerShell):

```powershell
# Start in background (logs -> logs/server.out.log & logs/server.err.log)
.\examples\pi_h3_sm75\start_server.ps1 -BindHost 127.0.0.1 -Port 8195

# Stop background server
.\examples\pi_h3_sm75\stop_server.ps1
```

### API Endpoints

- `GET /health` or `GET /api/status` — GPU telemetry, VRAM, loaded model state, active/queued jobs
- `POST /api/model/load` — Load & keep `transformer` + `audio_vae` resident in VRAM
- `POST /api/model/unload` — Unload models and release VRAM
- `POST /api/probe` — Run staged safety/perf probes (`ops`, `block`, `vram`)
- `POST /api/sample` — Run sampling job with resident model, returns MP4 + JSON sidecar
- `GET /api/jobs` / `GET /api/jobs/<id>` — List jobs or inspect live step/block progress and timings
- `POST /api/jobs/<id>/cancel` — Cancel queued job (or stop running job at next block/step)
- `GET /outputs/<filename>` — Download generated MP4/JSON/log files (supports Range)

```powershell
# 1. Load model once into 22GB VRAM
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8195/api/model/load -ContentType 'application/json' -Body (@{
  transformer = 'F:\models\pi-H3-OrbitQuant-W4A8\transformer_ref_4step'
  audio_vae   = 'D:\minimax_h3_audio_vae_fp32.safetensors'
  attention   = 'efficient'
} | ConvertTo-Json)

# 2. Trigger a lightweight probe
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8195/api/probe -ContentType 'application/json' -Body (@{
  stages = @('ops', 'block')
  seq    = 8192
} | ConvertTo-Json)

# 3. Trigger a 124-frame 0.5MP sampling job (pass wait=$true to block until done)
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8195/api/sample -ContentType 'application/json' -Body (@{
  condition = 'C:\Users\sheepserver\Desktop\h3_sm75_server_git\outputs\_cat_ref2va.cond.safetensors'
  width     = 864
  height    = 576
  frames    = 124
  steps     = 4
  seed      = 4106
  ffn_chunk = 4096
  attn_head_chunk = 14
} | ConvertTo-Json)
```
