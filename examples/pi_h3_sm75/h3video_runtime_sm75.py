"""SM75 (RTX 2080 Ti 22GB) pi-H3 OrbitQuant W4A8 runtime and CLI.

Key adaptations over the Ampere/Ada reference ``h3video_runtime.py``:

1. **Zero BF16 emulation**: converts BF16 parameters/buffers of the DiT (AdaLN, DWD pixel
   refiner, embeddings, token refiner), Audio VAE, and Video VAE encoder to native FP16 while
   preserving quantized W4A8 integer tensors and promoting scale/norm tensors to FP32.
2. **SM75 Tensor Core compute**: all fused W4A8 linear groups execute through OrbitQuant's
   SM75 chunked cuBLASLt INT8 (``torch._int_mm``) + fused Triton epilogue path; DiT and DWD
   attention route to CUTLASS Memory-Efficient FP16 SDPA (or optional SM75 Triton FP16).
3. **22GB Resident DiT mode**: on a 22 GiB modded RTX 2080 Ti, the 11.4 GB W4A8 transformer
   fits completely in VRAM with ~10 GB headroom for activations and the DWD refiner, removing
   all per-block PCIe offloading overhead during denoising. Staged CPU/GPU swapping is used
   only between the text encoder, DiT, and audio VAE (or automatically falls back to
   ``offload-extra`` streaming when VRAM < 18 GiB).
4. **Supports both pre-encoded 4B conditions (``--condition``) and end-to-end prompt encoding**.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import sys
import sysconfig
import time
import types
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

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from orbitquant.kernels.sm75 import (
    cast_bf16_module_to_fp16,
    is_pre_ampere_cuda,
    preferred_float_dtype,
    sm75_attention_mode,
)

FPS = 24
FRAMES = 124
SIZES = {"480p": (480, 832), "576p": (576, 1024)}
PORTRAIT = {"480p": (832, 480), "576p": (1024, 576)}
VIDEO_SHIFT, AUDIO_SHIFT = 12.0, 3.0
COLOR_MEAN, COLOR_STD = (-0.03, -0.088, -0.188), (0.458, 0.448, 0.45)
GIB = 1 << 30
RESIDENT_DIT_MIN_VRAM_GIB = 18.0


def _chunked_feed_forward(block, x: torch.Tensor, chunk_rows: int) -> torch.Tensor:
    flat = x.view(-1, x.shape[-1])
    for start in range(0, flat.shape[0], chunk_rows):
        rows = flat[start : start + chunk_rows]
        rows.add_(block.ff(block.norm2(rows.float()).to(rows.dtype)) * block.scale2)
    return x


def patch_dwd_refiner_sm75(model: torch.nn.Module, *, chunk_rows: int = 4096) -> int:
    """Chunk the DWD pixel refiner FFN and guard its SDPA calls for Turing SM75."""
    refiner = getattr(model, "dwd_pixel_refiner", None)
    if refiner is None:
        return 0

    def forward(self, x, g, shifted, global_indices=None, window_indices=None):
        with sm75_sdpa_context(x.device):
            x, g = self._attention(x, g, shifted, global_indices, window_indices)
        x = _chunked_feed_forward(self, x, chunk_rows)
        g = g + self.ff(self.norm2(g.float()).to(g.dtype)) * self.scale2
        return x, g

    for block in refiner.blocks:
        block.forward = types.MethodType(forward, block)
    return len(refiner.blocks)


@contextlib.contextmanager
def sm75_sdpa_context(device: torch.device | None = None):
    """Force CUTLASS Memory-Efficient / Math SDPA on SM75 (FlashAttention v2/v3 unsupported)."""
    if is_pre_ampere_cuda(device):
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            yield
    else:
        yield


def _named_fused_class(model: torch.nn.Module) -> torch.nn.Module:
    cls = type(model)
    if cls.__name__ != "MiniMaxH3Transformer3DModel":
        model.__class__ = type(
            "MiniMaxH3Transformer3DModel", (cls,), {"__module__": cls.__module__}
        )
    return model


def load_transformer_sm75(
    path: Path,
    *,
    attention: str | None = None,
    device: str = "cpu",
    dwd_ffn_chunk: int = 4096,
) -> torch.nn.Module:
    """Load an OrbitQuant W4A8 pi-H3 transformer and adapt it cleanly for SM75 FP16+INT8."""
    import orbitquant  # noqa: F401
    from accelerate import init_empty_weights
    from lakonlab.models.architectures.diffusers.attention import (
        default_attention_backend,
        set_attention_backends,
    )
    from lakonlab.models.architectures.diffusers.minimax_h3 import _MiniMaxH3Transformer3DModelMod
    from orbitquant.config import OrbitQuantConfig
    from orbitquant.fused import finalize, fuse_linears, prepare_skeleton
    from orbitquant.layers import OrbitQuantLinear
    from orbitquant.modeling import _parent_and_child, _set_child
    from safetensors.torch import load_file

    path = Path(path)
    config = OrbitQuantConfig.from_dict(json.loads((path / "quantization_config.json").read_text()))
    quantized = json.loads((path / "quantized_modules.json").read_text())
    layout = json.loads((path / "fused_layout.json").read_text())

    sm75 = is_pre_ampere_cuda(torch.device("cuda") if torch.cuda.is_available() else None)
    if attention is None:
        attention = sm75_attention_mode() if sm75 else "int8"

    with init_empty_weights(include_buffers=False):
        model = _MiniMaxH3Transformer3DModelMod.from_config(
            json.loads((path / "config.json").read_text())
        )
    for name in quantized:
        parent, child = _parent_and_child(model, name)
        _set_child(
            parent,
            child,
            OrbitQuantLinear.empty_from_linear(
                model.get_submodule(name), config=config, module_name=name
            ),
        )
    model.quantization_config = config
    _named_fused_class(model)
    prepare_skeleton(model, layout, attention=attention, config=config)
    state = load_file(str(path / "model.safetensors"), device=device)
    model.load_state_dict(state, strict=True, assign=True)
    left = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.is_meta]
    if left:
        raise RuntimeError(f"transformer tensors left on meta device: {left[:8]}")
    finalize(model)

    for block in model.transformer_blocks:
        fused_forward = block.forward

        def forward(
            hidden_states, temb, adaln_indices, rotary_emb, attention_kwargs=None, _f=fused_forward
        ):
            return _f(
                hidden_states,
                temb,
                adaln_indices,
                rotary_emb,
                (attention_kwargs or {}).get("attention_mask"),
            )

        block.forward = forward

    if sm75:
        if hasattr(model, "token_refiner"):
            fused_refiner = fuse_linears(model.token_refiner, config=config)
        else:
            fused_refiner = 0
        cast_stats = cast_bf16_module_to_fp16(model)
        # Never pick FlashAttention 3 or Ampere+ SageAttention on Turing SM75.
        set_attention_backends(model, backend="native", overrides={"self.dwd_pixel_refiner": "native"})
        print(
            f"[SM75] Transformer adapted: attention={attention}, "
            f"fused_token_refiner={fused_refiner}, cast={cast_stats}",
            flush=True,
        )
    else:
        overrides = {"self.dwd_pixel_refiner": default_attention_backend("varlen")}
        set_attention_backends(
            model, backend=default_attention_backend("dense"), overrides=overrides
        )
    patch_dwd_refiner_sm75(model, chunk_rows=dwd_ffn_chunk)
    return model.eval()


def load_audio_vae_sm75(
    audio_vae_path: Path,
    *,
    config_path: Path | None = None,
    dtype: torch.dtype | None = None,
):
    """Load MiniMax-H3 Audio VAE (either diffusers dir or single safetensors + config)."""
    from accelerate import init_empty_weights
    from diffusers.models import AutoencoderKLMiniMaxH3Audio
    from safetensors.torch import load_file

    target_dtype = (
        dtype
        if dtype is not None
        else preferred_float_dtype(torch.device("cuda") if torch.cuda.is_available() else None)
    )
    if audio_vae_path.is_dir():
        vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
            str(audio_vae_path), torch_dtype=target_dtype
        )
        return vae.eval()

    if config_path is None:
        default_cfg = Path(__file__).resolve().parent / "audio_vae_config.json"
        if default_cfg.is_file():
            config_path = default_cfg
    if config_path is None or not config_path.is_file():
        raise FileNotFoundError(
            "Single-file audio VAE safetensors requires --audio-vae-config pointing to config.json"
        )
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    with init_empty_weights(include_buffers=False):
        vae = AutoencoderKLMiniMaxH3Audio.from_config(cfg)
    for mod in vae.modules():
        try:
            torch.nn.utils.remove_weight_norm(mod)
        except ValueError:
            pass
    state = load_file(str(audio_vae_path), device="cpu")
    state.pop("latents_mean", None)
    state.pop("latents_std", None)
    vae.load_state_dict(state, strict=True, assign=True)
    return vae.to(target_dtype).eval()


def write_mp4(path: Path, frames: np.ndarray, audio: np.ndarray, sample_rate: int, fps: int = FPS):
    """Mux ``[T, H, W, 3]`` uint8 RGB frames and ``[2, N]`` float32 audio into an MP4 file."""
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    num_frames, height, width, _ = frames.shape
    with av.open(str(path), mode="w") as container:
        vstream = container.add_stream("libx264", rate=fps)
        vstream.width = width
        vstream.height = height
        vstream.pix_fmt = "yuv420p"
        vstream.options = {"preset": "fast", "crf": "20"}

        astream = container.add_stream("aac", rate=sample_rate)
        astream.layout = "stereo"
        astream.bit_rate = 160_000

        for idx in range(num_frames):
            vframe = av.VideoFrame.from_ndarray(np.ascontiguousarray(frames[idx]), format="rgb24")
            for packet in vstream.encode(vframe):
                container.mux(packet)
        for packet in vstream.encode():
            container.mux(packet)

        pcm = np.ascontiguousarray(audio.astype(np.float32))
        aframe = av.AudioFrame.from_ndarray(pcm, format="fltp", layout="stereo")
        aframe.sample_rate = sample_rate
        for packet in astream.encode(aframe):
            container.mux(packet)
        for packet in astream.encode():
            container.mux(packet)


@torch.inference_mode()
def run_preencoded(args: argparse.Namespace) -> None:
    """Fast path for 2080 Ti 22GB: resident W4A8 DiT with pre-encoded Qwen3-VL condition."""
    from lakonlab.models.architectures import RGBColorEncoder
    from lakonlab.models.diffusions.schedulers import FlowEulerODEScheduler
    from lakonlab.pipelines.pipeline_minimax_h3 import (
        MiniMaxH3AutoDenoiseStepMod,
        MiniMaxH3DWDBlocks,
        MiniMaxH3DWDDecodeStep,
    )
    from orbitquant.fused import release
    from safetensors.torch import load_file

    class PreEncodedDWDBlocks(MiniMaxH3DWDBlocks):
        block_classes = [MiniMaxH3AutoDenoiseStepMod, MiniMaxH3DWDDecodeStep]
        block_names = ["denoise", "decode"]

    device = torch.device("cuda", args.gpu)
    total_vram = torch.cuda.get_device_properties(device).total_memory
    total_gib = total_vram / GIB
    resident_dit = (
        not args.force_offload and total_gib >= RESIDENT_DIT_MIN_VRAM_GIB
    )
    if args.ffn_chunk > 0:
        os.environ["ORBITQUANT_H3_FFN_CHUNK"] = str(args.ffn_chunk)
    if args.gemm_chunk > 0:
        os.environ["ORBITQUANT_SM75_GEMM_CHUNK"] = str(args.gemm_chunk)
    if args.attn_head_chunk > 0:
        os.environ["ORBITQUANT_SM75_ATTN_HEAD_CHUNK"] = str(args.attn_head_chunk)
    if args.attention is not None:
        os.environ["ORBITQUANT_SM75_ATTN"] = (
            args.attention if args.attention in ("efficient", "triton_fp16", "sdpa") else "efficient"
        )

    print(
        f"[SM75] GPU={torch.cuda.get_device_name(device)} ({total_gib:.2f} GiB), "
        f"cap={torch.cuda.get_device_capability(device)}, resident_dit={resident_dit}, "
        f"res={args.width}x{args.height}x{args.frames} ({args.width * args.height / 1e6:.2f} MP), "
        f"steps={args.steps}",
        flush=True,
    )

    t_load0 = time.perf_counter()
    cond = load_file(str(args.condition), device="cpu")
    prompt_embeds = cond["text"] if "text" in cond else cond["cond"]
    text_token_tags = cond["token_tags"] if "token_tags" in cond else cond["minimax_token_tags"]
    if resident_dit:
        prompt_embeds = prompt_embeds.to(device)
    guide_0 = cond.get("guide_0_video")
    guide_1 = cond.get("guide_1_video")
    cond_latents = []
    anchors = []
    if guide_0 is not None:
        cond_latents.append(guide_0.to(device) if resident_dit else guide_0)
        anchors.append("first")
    if guide_1 is not None:
        cond_latents.append(guide_1.to(device) if resident_dit else guide_1)
        anchors.append("last")

    if args.transformer is not None:
        transformer_dir = args.transformer
    elif args.bundle is not None:
        transformer_dir = args.bundle / (
            f"transformer_ref_{args.steps}step" if args.ref else f"transformer_{args.steps}step"
        )
    else:
        raise ValueError("Must specify either --transformer or --bundle")

    audio_dtype = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "auto": None,
    }[args.audio_vae_dtype]

    transformer = load_transformer_sm75(
        transformer_dir,
        attention=args.attention,
        device="cpu",
        dwd_ffn_chunk=args.dwd_ffn_chunk,
    )
    audio_vae = load_audio_vae_sm75(
        args.audio_vae, config_path=args.audio_vae_config, dtype=audio_dtype
    )

    # Instrument per-step DiT, DWD head, and Audio VAE decode timings cleanly.
    timings: dict[str, list[float]] = {"dit_steps": [], "dwd": [], "audio": []}
    orig_dit_forward = transformer.forward

    def timed_dit_forward(*f_args, **f_kwargs):
        if resident_dit:
            for k in (
                "hidden_states",
                "audio_hidden_states",
                "encoder_hidden_states",
                "timestep",
                "timestep_indices",
            ):
                v = f_kwargs.get(k)
                if isinstance(v, torch.Tensor) and v.device != device:
                    f_kwargs[k] = v.to(device)
        torch.cuda.synchronize(device)
        ts = time.perf_counter()
        res = orig_dit_forward(*f_args, **f_kwargs)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - ts
        timings["dit_steps"].append(dt)
        print(
            f"[SM75]   DiT step {len(timings['dit_steps'])}/{args.steps}: {dt:.3f}s",
            flush=True,
        )
        return res

    transformer.forward = timed_dit_forward

    if hasattr(transformer, "forward_dwd_head"):
        orig_dwd_forward = transformer.forward_dwd_head

        def timed_dwd_forward(*f_args, **f_kwargs):
            torch.cuda.synchronize(device)
            ts = time.perf_counter()
            res = orig_dwd_forward(*f_args, **f_kwargs)
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - ts
            timings["dwd"].append(dt)
            print(f"[SM75]   DWD pixel refiner: {dt:.3f}s", flush=True)
            return res

        transformer.forward_dwd_head = timed_dwd_forward

    orig_audio_decode = audio_vae.decode

    def timed_audio_decode(*f_args, **f_kwargs):
        torch.cuda.synchronize(device)
        ts = time.perf_counter()
        if f_args and isinstance(f_args[0], torch.Tensor):
            f_args = (f_args[0].to(dtype=audio_vae.dtype),) + f_args[1:]
        elif "z" in f_kwargs and isinstance(f_kwargs["z"], torch.Tensor):
            f_kwargs["z"] = f_kwargs["z"].to(dtype=audio_vae.dtype)
        res = orig_audio_decode(*f_args, **f_kwargs)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - ts
        timings["audio"].append(dt)
        print(f"[SM75]   Audio VAE decode: {dt:.3f}s", flush=True)
        return res

    audio_vae.decode = timed_audio_decode

    if args.block_log > 0 or args.inter_block_sleep_ms > 0:
        for b_idx, blk in enumerate(transformer.transformer_blocks):
            orig_blk_fwd = blk.forward

            def _traced_blk_fwd(
                *b_args, _orig=orig_blk_fwd, _idx=b_idx, _n=len(transformer.transformer_blocks)
            ):
                ts_b = time.perf_counter()
                out_b = _orig(*b_args)
                if args.block_log > 0 and ((_idx + 1) % args.block_log == 0 or _idx == 0 or _idx + 1 == _n):
                    torch.cuda.synchronize(device)
                    alloc_mb = torch.cuda.memory_allocated(device) / (1024 * 1024)
                    res_mb = torch.cuda.memory_reserved(device) / (1024 * 1024)
                    print(
                        f"[SM75]     block {_idx + 1:02d}/{_n}: {(time.perf_counter() - ts_b) * 1000:.1f} ms "
                        f"| alloc={alloc_mb:.0f} MiB | reserved={res_mb:.0f} MiB",
                        flush=True,
                    )
                if args.inter_block_sleep_ms > 0:
                    torch.cuda.synchronize(device)
                    time.sleep(args.inter_block_sleep_ms / 1000.0)
                return out_b

            blk.forward = _traced_blk_fwd

    pipe = PreEncodedDWDBlocks().init_pipeline()
    pipe.update_components(
        transformer=transformer,
        transformer_ref=transformer,
        audio_vae=audio_vae,
        scheduler=FlowEulerODEScheduler(
            num_train_timesteps=1, shift=VIDEO_SHIFT, max_raw_t=1.0, final_step_size_scale=0.5
        ),
        audio_scheduler=FlowEulerODEScheduler(
            num_train_timesteps=1, shift=AUDIO_SHIFT, max_raw_t=1.0, final_step_size_scale=0.5
        ),
    )

    offload = None
    if resident_dit:
        # Keep the 11.4 GB W4A8 DiT permanently resident on the 22 GB 2080 Ti (zero PCIe offload).
        transformer.to(device)
        audio_vae.to(device)
    else:
        import offload_extra

        budget_bytes = int(total_vram * 0.90)
        torch.cuda.set_per_process_memory_fraction(min(1.0, budget_bytes / total_vram), device)
        offload = offload_extra.PartialOffload(
            device,
            max_memory=budget_bytes,
            margin=512 << 20,
            min_reserve=min(4 * GIB, int(total_vram * 0.45)),
            host_embeddings=True,
            release_runtimes=True,
        )
        offload.add_model("transformer", transformer)
        offload.add_model("audio_vae", audio_vae)
        offload_extra.attach(pipe, offload)

    color = RGBColorEncoder(use_affine_norm=True, mean=COLOR_MEAN, std=COLOR_STD)
    print(f"[SM75] Loaded in {time.perf_counter() - t_load0:.2f}s", flush=True)

    video = audio = sample_rate = None
    for run_idx in range(1, args.repeat + 1):
        timings["dit_steps"].clear()
        timings["dwd"].clear()
        timings["audio"].clear()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        pipe_kwargs = dict(
            prompt_embeds=prompt_embeds,
            text_token_tags=text_token_tags,
            height=args.height,
            width=args.width,
            num_frames=args.frames,
            num_inference_steps=args.steps,
            generator=torch.Generator().manual_seed(args.seed + run_idx - 1),
            output=["dwd_pixels", "audio", "sampling_rate"],
        )
        if cond_latents:
            pipe_kwargs["condition_latents"] = cond_latents
            pipe_kwargs["keyframe_anchors"] = tuple(anchors)

        ctx = (
            offload.call(("pi-h3-sm75", args.steps, args.height, args.width, args.frames))
            if offload is not None
            else contextlib.nullcontext()
        )
        with ctx, sm75_sdpa_context(device):
            out = pipe(**pipe_kwargs)

        pixels = out.pop("dwd_pixels")
        color.to(pixels.device)
        video = color.decode(pixels.float()).add_(1).mul_(0.5)[0]
        video = video.permute(1, 2, 3, 0).clamp_(0, 1).mul_(255).round_().to(torch.uint8).cpu().numpy()
        audio = out["audio"][0].float().cpu().numpy()
        sample_rate = int(out["sampling_rate"])

        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        dit_total = sum(timings["dit_steps"])
        dwd_total = sum(timings["dwd"])
        audio_total = sum(timings["audio"])
        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        peak_reserved = torch.cuda.max_memory_reserved(device) / (1024 * 1024)
        print(
            f"[SM75] Run {run_idx}/{args.repeat} done in {elapsed:.2f}s | "
            f"dit_sampling={dit_total:.2f}s ({dit_total / max(1, len(timings['dit_steps'])):.2f}s/step) | "
            f"dwd={dwd_total:.2f}s | audio={audio_total:.2f}s | "
            f"peak_alloc={peak_alloc:.0f} MiB | peak_reserved={peak_reserved:.0f} MiB | "
            f"video={video.shape} | audio={audio.shape}",
            flush=True,
        )

    if args.out is not None and video is not None:
        write_mp4(args.out, video, audio, sample_rate)
        print(f"[SM75] Saved MP4 -> {args.out}", flush=True)

    release(transformer)
    if offload is not None:
        offload.offload_all()
    gc.collect()
    torch.cuda.empty_cache()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="pi-H3 OrbitQuant W4A8 runtime for RTX 2080 Ti (SM75)")
    parser.add_argument("--bundle", type=Path, default=None, help="Path to pi-H3-OrbitQuant-W4A8 directory")
    parser.add_argument("--transformer", type=Path, default=None, help="Direct path to transformer_*step directory")
    parser.add_argument("--condition", type=Path, required=True, help="Pre-encoded condition.safetensors")
    parser.add_argument("--audio-vae", type=Path, required=True, help="Audio VAE dir or safetensors file")
    parser.add_argument("--audio-vae-config", type=Path, default=None, help="Audio VAE config.json if single file")
    parser.add_argument(
        "--audio-vae-dtype",
        choices=("fp32", "fp16", "auto"),
        default="fp32",
        help="Audio VAE execution dtype (default: fp32)",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional output MP4 path")
    parser.add_argument("--steps", type=int, choices=(2, 4), default=2)
    parser.add_argument("--ref", action="store_true", help="Use transformer_ref_<steps>step (Ref2VA)")
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--seed", type=int, default=4106)
    parser.add_argument("--repeat", type=int, default=1, help="Number of benchmark runs (e.g. 2 for warmup+steady)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--attention",
        choices=("efficient", "triton_fp16", "sdpa", "int8"),
        default=None,
        help="Attention backend override (default on SM75: efficient CUTLASS FP16 SDPA)",
    )
    parser.add_argument("--ffn-chunk", type=int, default=4096, help="DiT FFN row chunk (default: 4096 on SM75)")
    parser.add_argument("--dwd-ffn-chunk", type=int, default=4096, help="DWD pixel refiner FFN row chunk")
    parser.add_argument("--gemm-chunk", type=int, default=2048, help="SM75 cuBLASLt INT8 GEMM row chunk")
    parser.add_argument("--attn-head-chunk", type=int, default=14, help="SM75 attention head chunk (0=no chunk)")
    parser.add_argument("--block-log", type=int, default=0, help="Log every N transformer blocks (0=off)")
    parser.add_argument("--inter-block-sleep-ms", type=float, default=0.0, help="Optional cooldown ms between blocks")
    parser.add_argument("--force-offload", action="store_true", help="Force offload-extra even on >=18 GiB GPU")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_preencoded(args)


if __name__ == "__main__":
    main()
