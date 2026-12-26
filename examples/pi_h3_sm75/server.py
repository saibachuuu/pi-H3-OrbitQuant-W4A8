"""Background HTTP API server for SM75 (RTX 2080 Ti 22GB) pi-H3 OrbitQuant W4A8.

Features:
- Keeps the 11.4 GB W4A8 DiT + Audio VAE resident in VRAM across requests (zero reload wait).
- Single serial GPU worker queue so concurrent HTTP requests never fight over VRAM.
- Pure Python stdlib HTTP server (zero extra dependencies) with live job progress & GPU telemetry.

Endpoints:
  GET  /health                     Liveness & quick status
  GET  /api/status                 GPU telemetry, loaded model state, active/queued jobs
  GET  /api/jobs                   List all jobs (newest first)
  GET  /api/jobs/<id>              Full job details, live progress, timings, output URL
  POST /api/jobs/<id>/cancel       Cancel a queued job (or request stop at next block/step)
  POST /api/model/load             Enqueue model load (transformer + audio_vae)
  POST /api/model/unload           Enqueue model unload and free VRAM
  POST /api/probe                  Enqueue staged hardware/kernel probe (ops, block, vram)
  POST /api/sample                 Enqueue video+audio sampling job -> MP4 + JSON sidecar
  GET  /outputs/<filename>         Download generated MP4/JSON files (supports Range)
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import mimetypes
import os
import queue
import sys
import threading
import time
import traceback
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

# Bootstrap isolated .deps, src/, Windows TCC & Python 3.12 headers via h3video_runtime_sm75.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import h3video_runtime_sm75 as rt  # noqa: E402
import probe_sm75_load as probe_mod  # noqa: E402
import torch  # noqa: E402


class JobCancelledError(RuntimeError):
    """Raised cleanly at block/step boundaries when a running job is cancelled."""


class EngineState:
    """Owns the loaded models and executes all CUDA work serially on one worker thread."""

    def __init__(self, *, gpu: int = 0, out_dir: Path):
        self.gpu = gpu
        self.device = torch.device("cuda", gpu)
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.lock = threading.RLock()
        self.jobs: dict[str, dict[str, Any]] = {}
        self.job_order: list[str] = []
        self.cancel_flags: dict[str, threading.Event] = {}
        self.active_job_id: str | None = None
        self.task_queue: queue.Queue[str] = queue.Queue()

        # Resident model handles (only mutated by the worker thread).
        self.transformer: torch.nn.Module | None = None
        self.audio_vae: torch.nn.Module | None = None
        self.pipe: Any = None
        self.color: Any = None
        self.offload: Any = None
        self.resident_dit: bool = False
        self.model_meta: dict[str, Any] | None = None

        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._worker_loop, name="sm75-gpu-worker", daemon=True)
        self._worker.start()

    # ------------------------------------------------------------------
    # Job management
    # ------------------------------------------------------------------
    def submit(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        job_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        now = time.time()
        job = {
            "id": job_id,
            "kind": kind,
            "status": "queued",
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            "payload": payload,
            "progress": {"stage": "queued"},
            "result": None,
            "error": None,
        }
        with self.lock:
            self.jobs[job_id] = job
            self.job_order.insert(0, job_id)
            self.cancel_flags[job_id] = threading.Event()
        self.task_queue.put(job_id)
        return self._snapshot_job(job_id)

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            flag = self.cancel_flags[job_id]
            flag.set()
            if job["status"] == "queued":
                job["status"] = "cancelled"
                job["finished_at"] = time.time()
                job["progress"] = {"stage": "cancelled"}
            return self._snapshot_job(job_id)

    def wait_for(self, job_id: str, timeout: float | None = None) -> dict[str, Any] | None:
        deadline = None if timeout is None else (time.time() + timeout)
        while True:
            snap = self.get_job(job_id)
            if snap is None or snap["status"] in ("done", "failed", "cancelled"):
                return snap
            if deadline is not None and time.time() >= deadline:
                return snap
            time.sleep(0.25)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.lock:
            return self._snapshot_job(job_id)

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.lock:
            return [self._snapshot_job(jid) for jid in self.job_order[:limit]]

    def _snapshot_job(self, job_id: str) -> dict[str, Any] | None:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        return json.loads(json.dumps(job, default=str))

    def _update_progress(self, job_id: str, **fields: Any) -> None:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is not None:
                job["progress"].update(fields)

    def status_snapshot(self) -> dict[str, Any]:
        with self.lock:
            queued = sum(1 for j in self.jobs.values() if j["status"] == "queued")
            active = self._snapshot_job(self.active_job_id) if self.active_job_id else None
            model_meta = json.loads(json.dumps(self.model_meta, default=str)) if self.model_meta else None
        vram = None
        if torch.cuda.is_available():
            try:
                free_b, total_b = torch.cuda.mem_get_info(self.device)
                vram = {
                    "alloc_mib": round(torch.cuda.memory_allocated(self.device) / (1024 * 1024), 1),
                    "reserved_mib": round(torch.cuda.memory_reserved(self.device) / (1024 * 1024), 1),
                    "free_mib": round(free_b / (1024 * 1024), 1),
                    "total_mib": round(total_b / (1024 * 1024), 1),
                }
            except Exception:
                vram = None
        return {
            "ok": True,
            "gpu": torch.cuda.get_device_name(self.device) if torch.cuda.is_available() else "none",
            "capability": list(torch.cuda.get_device_capability(self.device)) if torch.cuda.is_available() else None,
            "telemetry": probe_mod.gpu_telemetry(),
            "vram": vram,
            "model_loaded": model_meta is not None,
            "model": model_meta,
            "queued_jobs": queued,
            "active_job": active,
            "out_dir": str(self.out_dir),
        }

    # ------------------------------------------------------------------
    # Serial GPU worker
    # ------------------------------------------------------------------
    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job_id = self.task_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            with self.lock:
                job = self.jobs.get(job_id)
                if job is None or job["status"] == "cancelled":
                    self.task_queue.task_done()
                    continue
                job["status"] = "running"
                job["started_at"] = time.time()
                job["progress"] = {"stage": "starting"}
                self.active_job_id = job_id
                kind = job["kind"]
                payload = dict(job["payload"])
                cancel_evt = self.cancel_flags[job_id]

            try:
                if kind == "load":
                    result = self._do_load(job_id, payload)
                elif kind == "unload":
                    result = self._do_unload(job_id)
                elif kind == "probe":
                    result = self._do_probe(job_id, payload)
                elif kind == "sample":
                    result = self._do_sample(job_id, payload, cancel_evt)
                else:
                    raise ValueError(f"Unknown job kind: {kind!r}")
                with self.lock:
                    job["status"] = "done"
                    job["result"] = result
                    job["progress"]["stage"] = "done"
                    job["finished_at"] = time.time()
            except JobCancelledError:
                with self.lock:
                    job["status"] = "cancelled"
                    job["progress"]["stage"] = "cancelled"
                    job["finished_at"] = time.time()
            except Exception as exc:
                tb = traceback.format_exc()
                print(f"[SM75-SRV] Job {job_id} ({kind}) failed:\n{tb}", flush=True)
                with self.lock:
                    job["status"] = "failed"
                    job["error"] = f"{type(exc).__name__}: {exc}"
                    job["traceback"] = tb
                    job["progress"]["stage"] = "failed"
                    job["finished_at"] = time.time()
            finally:
                with self.lock:
                    if self.active_job_id == job_id:
                        self.active_job_id = None
                self.task_queue.task_done()

    # ------------------------------------------------------------------
    # Core GPU actions
    # ------------------------------------------------------------------
    def _unload_internal(self) -> None:
        from orbitquant.fused import release

        if self.transformer is not None:
            try:
                release(self.transformer)
            except Exception:
                pass
        if self.offload is not None:
            try:
                self.offload.offload_all()
            except Exception:
                pass
        self.transformer = None
        self.audio_vae = None
        self.pipe = None
        self.color = None
        self.offload = None
        self.resident_dit = False
        self.model_meta = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _do_unload(self, job_id: str) -> dict[str, Any]:
        self._update_progress(job_id, stage="unloading")
        t0 = time.perf_counter()
        self._unload_internal()
        dt = time.perf_counter() - t0
        return {"unloaded": True, "elapsed_s": round(dt, 3), "telemetry": probe_mod.gpu_telemetry()}

    @torch.inference_mode()
    def _do_load(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        from lakonlab.models.architectures import RGBColorEncoder
        from lakonlab.models.diffusions.schedulers import FlowEulerODEScheduler
        from lakonlab.pipelines.pipeline_minimax_h3 import (
            MiniMaxH3AutoDenoiseStepMod,
            MiniMaxH3DWDBlocks,
            MiniMaxH3DWDDecodeStep,
        )

        transformer_dir = Path(payload["transformer"]).resolve()
        audio_vae_path = Path(payload["audio_vae"]).resolve()
        audio_vae_cfg = Path(payload["audio_vae_config"]).resolve() if payload.get("audio_vae_config") else None
        audio_dtype_str = str(payload.get("audio_vae_dtype", "fp32"))
        attention = payload.get("attention", "auto")
        if attention in (None, "", "auto"):
            from orbitquant.kernels.sm75 import sm75_attention_mode

            attention = sm75_attention_mode(self.device)
        dwd_ffn_chunk = int(payload.get("dwd_ffn_chunk", 4096))
        force_offload = bool(payload.get("force_offload", False))
        force_reload = bool(payload.get("force_reload", False))

        if (
            not force_reload
            and self.model_meta is not None
            and self.model_meta["transformer"] == str(transformer_dir)
            and self.model_meta["audio_vae"] == str(audio_vae_path)
            and self.model_meta["attention"] == attention
            and self.model_meta["audio_vae_dtype"] == audio_dtype_str
        ):
            return {"reused": True, "model": self.model_meta}

        if self.transformer is not None:
            self._update_progress(job_id, stage="unloading_previous")
            self._unload_internal()

        if attention in ("int8", "efficient", "triton_fp16", "sdpa"):
            os.environ["ORBITQUANT_SM75_ATTN"] = attention

        total_vram = torch.cuda.get_device_properties(self.device).total_memory
        total_gib = total_vram / rt.GIB
        resident_dit = (not force_offload) and total_gib >= rt.RESIDENT_DIT_MIN_VRAM_GIB
        audio_dtype = {"fp32": torch.float32, "fp16": torch.float16, "auto": None}[audio_dtype_str]

        t0 = time.perf_counter()
        self._update_progress(job_id, stage="loading_transformer")
        transformer = rt.load_transformer_sm75(
            transformer_dir,
            attention=attention,
            device="cpu",
            dwd_ffn_chunk=dwd_ffn_chunk,
        )

        self._update_progress(job_id, stage="loading_audio_vae")
        audio_vae = rt.load_audio_vae_sm75(
            audio_vae_path, config_path=audio_vae_cfg, dtype=audio_dtype
        )

        class PreEncodedDWDBlocks(MiniMaxH3DWDBlocks):
            block_classes = [MiniMaxH3AutoDenoiseStepMod, MiniMaxH3DWDDecodeStep]
            block_names = ["denoise", "decode"]

        pipe = PreEncodedDWDBlocks().init_pipeline()
        pipe.update_components(
            transformer=transformer,
            transformer_ref=transformer,
            audio_vae=audio_vae,
            scheduler=FlowEulerODEScheduler(
                num_train_timesteps=1, shift=rt.VIDEO_SHIFT, max_raw_t=1.0, final_step_size_scale=0.5
            ),
            audio_scheduler=FlowEulerODEScheduler(
                num_train_timesteps=1, shift=rt.AUDIO_SHIFT, max_raw_t=1.0, final_step_size_scale=0.5
            ),
        )

        offload = None
        if resident_dit:
            self._update_progress(job_id, stage="moving_to_vram")
            transformer.to(self.device)
            audio_vae.to(self.device)
        else:
            import offload_extra

            budget_bytes = int(total_vram * 0.90)
            torch.cuda.set_per_process_memory_fraction(min(1.0, budget_bytes / total_vram), self.device)
            offload = offload_extra.PartialOffload(
                self.device,
                max_memory=budget_bytes,
                margin=512 << 20,
                min_reserve=min(4 * rt.GIB, int(total_vram * 0.45)),
                host_embeddings=True,
                release_runtimes=True,
            )
            offload.add_model("transformer", transformer)
            offload.add_model("audio_vae", audio_vae)
            offload_extra.attach(pipe, offload)

        color = RGBColorEncoder(use_affine_norm=True, mean=rt.COLOR_MEAN, std=rt.COLOR_STD)
        torch.cuda.synchronize(self.device)
        load_s = time.perf_counter() - t0

        self.transformer = transformer
        self.audio_vae = audio_vae
        self.pipe = pipe
        self.color = color
        self.offload = offload
        self.resident_dit = resident_dit
        self.model_meta = {
            "transformer": str(transformer_dir),
            "audio_vae": str(audio_vae_path),
            "audio_vae_dtype": audio_dtype_str,
            "attention": attention,
            "dwd_ffn_chunk": dwd_ffn_chunk,
            "resident_dit": resident_dit,
            "load_s": round(load_s, 3),
            "vram_alloc_mib": round(torch.cuda.memory_allocated(self.device) / (1024 * 1024), 1),
            "vram_reserved_mib": round(torch.cuda.memory_reserved(self.device) / (1024 * 1024), 1),
        }
        return {"reused": False, "model": self.model_meta, "telemetry": probe_mod.gpu_telemetry()}

    @torch.inference_mode()
    def _do_probe(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        stages = payload.get("stages", ["ops", "block"])
        if isinstance(stages, str):
            stages = [s.strip() for s in stages.split(",") if s.strip()]
        seq = int(payload.get("seq", 8192))
        block_seqs = payload.get("block_seqs", [2048, 4096, 8192])
        if isinstance(block_seqs, str):
            block_seqs = [int(x.strip()) for x in block_seqs.split(",") if x.strip()]
        max_vram_gib = int(payload.get("max_vram_gib", 12))
        if self.model_meta is not None and "vram" in stages:
            # Cap VRAM integrity probe to free memory when a model is already resident.
            free_gib = int(torch.cuda.mem_get_info(self.device)[0] // rt.GIB)
            max_vram_gib = min(max_vram_gib, max(2, (free_gib - 2) & ~1))

        log_path = self.out_dir / f"{job_id}.probe.log"
        t0 = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as fp:
            probe_mod.log(
                f"API PROBE job={job_id} stages={stages} seq={seq} block_seqs={block_seqs} "
                f"max_vram_gib={max_vram_gib}",
                fp,
            )
            if "ops" in stages:
                self._update_progress(job_id, stage="probe_ops")
                probe_mod.probe_ops(seq, fp)
            if "block" in stages:
                self._update_progress(job_id, stage="probe_block")
                probe_mod.probe_single_block([int(s) for s in block_seqs], fp)
            if "vram" in stages:
                self._update_progress(job_id, stage="probe_vram")
                probe_mod.probe_vram_ladder(max_vram_gib, fp)
            probe_mod.log("PROBE COMPLETE", fp)
        lines = log_path.read_text(encoding="utf-8").splitlines()
        return {
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "log_file": str(log_path),
            "log_url": f"/outputs/{log_path.name}",
            "lines": lines,
            "telemetry": probe_mod.gpu_telemetry(),
        }

    @torch.inference_mode()
    def _do_sample(
        self, job_id: str, payload: dict[str, Any], cancel_evt: threading.Event
    ) -> dict[str, Any]:
        from safetensors.torch import load_file

        # Allow on-demand auto-load if transformer/audio_vae are passed in the sample payload.
        if payload.get("transformer") and payload.get("audio_vae"):
            self._do_load(job_id, payload)
        if self.transformer is None or self.audio_vae is None or self.pipe is None:
            raise RuntimeError("No model loaded. Call POST /api/model/load first (or pass transformer & audio_vae).")

        cond_path = Path(payload["condition"]).resolve()
        width = int(payload.get("width", 864))
        height = int(payload.get("height", 576))
        frames = int(payload.get("frames", rt.FRAMES))
        steps = int(payload.get("steps", 4))
        seed = int(payload.get("seed", 4106))
        ffn_chunk = int(payload.get("ffn_chunk", 4096))
        attn_head_chunk = int(payload.get("attn_head_chunk", 14))
        gemm_chunk = int(payload.get("gemm_chunk", 2048))
        block_log = int(payload.get("block_log", 10))
        inter_block_sleep_ms = float(payload.get("inter_block_sleep_ms", 0.0))
        write_video = bool(payload.get("write_mp4", True))
        out_name = payload.get("out_name") or f"{job_id}.mp4"
        out_path = (self.out_dir / Path(out_name).name).resolve()

        os.environ["ORBITQUANT_H3_FFN_CHUNK"] = str(ffn_chunk)
        os.environ["ORBITQUANT_SM75_ATTN_HEAD_CHUNK"] = str(attn_head_chunk)
        os.environ["ORBITQUANT_SM75_GEMM_CHUNK"] = str(gemm_chunk)
        req_attn = payload.get("attention")
        orig_attn_backends: list[tuple[Any, str]] = []
        if req_attn in ("int8", "efficient", "triton_fp16", "sdpa"):
            os.environ["ORBITQUANT_SM75_ATTN"] = req_attn
            seen_rt = set()
            for blk in self.transformer.transformer_blocks:
                rt_obj = getattr(blk, "oq_runtime", None)
                if rt_obj is not None and id(rt_obj) not in seen_rt:
                    seen_rt.add(id(rt_obj))
                    orig_attn_backends.append((rt_obj, rt_obj.attention_backend))
                    rt_obj.attention_backend = req_attn

        self._update_progress(job_id, stage="loading_condition")
        cond = load_file(str(cond_path), device="cpu")
        prompt_embeds = cond["text"] if "text" in cond else cond["cond"]
        text_token_tags = cond["token_tags"] if "token_tags" in cond else cond["minimax_token_tags"]
        if self.resident_dit:
            prompt_embeds = prompt_embeds.to(self.device)
        cond_latents = []
        anchors = []
        if cond.get("guide_0_video") is not None:
            g0 = cond["guide_0_video"]
            cond_latents.append(g0.to(self.device) if self.resident_dit else g0)
            anchors.append("first")
        if cond.get("guide_1_video") is not None:
            g1 = cond["guide_1_video"]
            cond_latents.append(g1.to(self.device) if self.resident_dit else g1)
            anchors.append("last")

        transformer = self.transformer
        audio_vae = self.audio_vae
        timings: dict[str, list[float]] = {"dit_steps": [], "dwd": [], "audio": []}
        orig_dit_forward = transformer.forward
        orig_dwd_forward = getattr(transformer, "forward_dwd_head", None)
        orig_audio_decode = audio_vae.decode
        orig_block_forwards = [b.forward for b in transformer.transformer_blocks]

        def timed_dit_forward(*f_args, **f_kwargs):
            if cancel_evt.is_set():
                raise JobCancelledError()
            if self.resident_dit:
                for k in (
                    "hidden_states",
                    "audio_hidden_states",
                    "encoder_hidden_states",
                    "timestep",
                    "timestep_indices",
                ):
                    v = f_kwargs.get(k)
                    if isinstance(v, torch.Tensor) and v.device != self.device:
                        f_kwargs[k] = v.to(self.device)
            step_num = len(timings["dit_steps"]) + 1
            self._update_progress(job_id, stage="dit_sampling", step=step_num, steps=steps, block=0)
            torch.cuda.synchronize(self.device)
            ts = time.perf_counter()
            res = orig_dit_forward(*f_args, **f_kwargs)
            torch.cuda.synchronize(self.device)
            dt = time.perf_counter() - ts
            timings["dit_steps"].append(round(dt, 4))
            self._update_progress(
                job_id,
                stage="dit_sampling",
                step=step_num,
                steps=steps,
                last_step_s=round(dt, 3),
                dit_steps_s=list(timings["dit_steps"]),
            )
            return res

        def timed_dwd_forward(*f_args, **f_kwargs):
            self._update_progress(job_id, stage="dwd_decode")
            torch.cuda.synchronize(self.device)
            ts = time.perf_counter()
            res = orig_dwd_forward(*f_args, **f_kwargs)
            torch.cuda.synchronize(self.device)
            dt = time.perf_counter() - ts
            timings["dwd"].append(round(dt, 4))
            return res

        def timed_audio_decode(*f_args, **f_kwargs):
            self._update_progress(job_id, stage="audio_decode")
            torch.cuda.synchronize(self.device)
            ts = time.perf_counter()
            if f_args and isinstance(f_args[0], torch.Tensor):
                f_args = (f_args[0].to(dtype=audio_vae.dtype),) + f_args[1:]
            elif "z" in f_kwargs and isinstance(f_kwargs["z"], torch.Tensor):
                f_kwargs["z"] = f_kwargs["z"].to(dtype=audio_vae.dtype)
            res = orig_audio_decode(*f_args, **f_kwargs)
            torch.cuda.synchronize(self.device)
            dt = time.perf_counter() - ts
            timings["audio"].append(round(dt, 4))
            return res

        n_blocks = len(transformer.transformer_blocks)
        for idx, (blk, orig_bf) in enumerate(zip(transformer.transformer_blocks, orig_block_forwards)):
            def _wrapped_blk(*b_args, _orig=orig_bf, _idx=idx):
                if cancel_evt.is_set():
                    raise JobCancelledError()
                out_b = _orig(*b_args)
                if block_log > 0 and ((_idx + 1) % block_log == 0 or _idx == 0 or _idx + 1 == n_blocks):
                    self._update_progress(
                        job_id,
                        block=_idx + 1,
                        blocks=n_blocks,
                        vram_alloc_mib=round(torch.cuda.memory_allocated(self.device) / (1024 * 1024), 1),
                    )
                if inter_block_sleep_ms > 0:
                    torch.cuda.synchronize(self.device)
                    time.sleep(inter_block_sleep_ms / 1000.0)
                return out_b

            blk.forward = _wrapped_blk

        transformer.forward = timed_dit_forward
        if orig_dwd_forward is not None:
            transformer.forward_dwd_head = timed_dwd_forward
        audio_vae.decode = timed_audio_decode

        try:
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()

            pipe_kwargs: dict[str, Any] = dict(
                prompt_embeds=prompt_embeds,
                text_token_tags=text_token_tags,
                height=height,
                width=width,
                num_frames=frames,
                num_inference_steps=steps,
                generator=torch.Generator().manual_seed(seed),
                output=["dwd_pixels", "audio", "sampling_rate"],
            )
            if cond_latents:
                pipe_kwargs["condition_latents"] = cond_latents
                pipe_kwargs["keyframe_anchors"] = tuple(anchors)

            ctx = (
                self.offload.call(("pi-h3-sm75", steps, height, width, frames))
                if self.offload is not None
                else contextlib.nullcontext()
            )
            with ctx, rt.sm75_sdpa_context(self.device):
                out = self.pipe(**pipe_kwargs)

            pixels = out.pop("dwd_pixels")
            self.color.to(pixels.device)
            video = self.color.decode(pixels.float()).add_(1).mul_(0.5)[0]
            video = (
                video.permute(1, 2, 3, 0).clamp_(0, 1).mul_(255).round_().to(torch.uint8).cpu().numpy()
            )
            audio = out["audio"][0].float().cpu().numpy()
            sample_rate = int(out["sampling_rate"])

            torch.cuda.synchronize(self.device)
            infer_s = time.perf_counter() - t0
            peak_alloc = round(torch.cuda.max_memory_allocated(self.device) / (1024 * 1024), 1)
            peak_reserved = round(torch.cuda.max_memory_reserved(self.device) / (1024 * 1024), 1)

            mux_s = 0.0
            out_size = 0
            if write_video:
                self._update_progress(job_id, stage="muxing_mp4")
                t_mux = time.perf_counter()
                rt.write_mp4(out_path, video, audio, sample_rate)
                mux_s = time.perf_counter() - t_mux
                out_size = out_path.stat().st_size

            dit_total = sum(timings["dit_steps"])
            active_attn = req_attn or (self.model_meta["attention"] if self.model_meta else None)
            result = {
                "attention": active_attn,
                "width": width,
                "height": height,
                "frames": frames,
                "steps": steps,
                "seed": seed,
                "dit_steps_s": timings["dit_steps"],
                "dit_sampling_s": round(dit_total, 3),
                "dit_avg_step_s": round(dit_total / max(1, len(timings["dit_steps"])), 3),
                "dwd_s": round(sum(timings["dwd"]), 3),
                "audio_s": round(sum(timings["audio"]), 3),
                "infer_total_s": round(infer_s, 3),
                "mux_s": round(mux_s, 3),
                "peak_alloc_mib": peak_alloc,
                "peak_reserved_mib": peak_reserved,
                "video_shape": list(video.shape),
                "audio_shape": list(audio.shape),
                "sample_rate": sample_rate,
                "output_path": str(out_path) if write_video else None,
                "output_url": f"/outputs/{out_path.name}" if write_video else None,
                "output_bytes": out_size,
                "telemetry": probe_mod.gpu_telemetry(),
            }
            if write_video:
                sidecar = out_path.with_suffix(".json")
                sidecar.write_text(
                    json.dumps({"job_id": job_id, "payload": payload, "result": result}, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            return result
        finally:
            for rt_obj, prev_backend in orig_attn_backends:
                rt_obj.attention_backend = prev_backend
            transformer.forward = orig_dit_forward
            if orig_dwd_forward is not None:
                transformer.forward_dwd_head = orig_dwd_forward
            audio_vae.decode = orig_audio_decode
            for blk, orig_bf in zip(transformer.transformer_blocks, orig_block_forwards):
                blk.forward = orig_bf


def make_handler(engine: EngineState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[SM75-HTTP] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            body = self.rfile.read(length)
            data = json.loads(body.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON request body must be an object")
            return data

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/health", "/api/status"):
                self._send_json(HTTPStatus.OK, engine.status_snapshot())
                return
            if path == "/api/jobs":
                self._send_json(HTTPStatus.OK, {"jobs": engine.list_jobs()})
                return
            if path.startswith("/api/jobs/"):
                job_id = unquote(path[len("/api/jobs/") :]).strip("/")
                job = engine.get_job(job_id)
                if job is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"job not found: {job_id}"})
                    return
                self._send_json(HTTPStatus.OK, job)
                return
            if path.startswith("/outputs/"):
                fname = Path(unquote(path[len("/outputs/") :])).name
                fpath = (engine.out_dir / fname).resolve()
                if not fpath.is_file() or fpath.parent != engine.out_dir.resolve():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"file not found: {fname}"})
                    return
                self._serve_file(fpath)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route: {path}"})

        def _serve_file(self, fpath: Path) -> None:
            size = fpath.stat().st_size
            ctype, _ = mimetypes.guess_type(str(fpath))
            ctype = ctype or "application/octet-stream"
            rng = self.headers.get("Range")
            start, end = 0, size - 1
            status = HTTPStatus.OK
            if rng and rng.startswith("bytes="):
                spec = rng[6:].split(",")[0].strip()
                s_str, _, e_str = spec.partition("-")
                if s_str:
                    start = int(s_str)
                if e_str:
                    end = min(int(e_str), size - 1)
                if start < 0 or start > end or start >= size:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT

            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            with fpath.open("rb") as fp:
                fp.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fp.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def do_DELETE(self) -> None:
            path = urlparse(self.path).path
            if path.startswith("/api/jobs/"):
                job_id = unquote(path[len("/api/jobs/") :]).strip("/")
                job = engine.cancel(job_id)
                if job is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"job not found: {job_id}"})
                    return
                self._send_json(HTTPStatus.OK, job)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route: {path}"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON: {exc}"})
                return

            if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                job_id = unquote(path[len("/api/jobs/") : -len("/cancel")]).strip("/")
                job = engine.cancel(job_id)
                if job is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"job not found: {job_id}"})
                    return
                self._send_json(HTTPStatus.OK, job)
                return

            kind_map = {
                "/api/model/load": "load",
                "/api/model/unload": "unload",
                "/api/probe": "probe",
                "/api/sample": "sample",
            }
            kind = kind_map.get(path)
            if kind is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route: {path}"})
                return

            if kind == "load" and (not body.get("transformer") or not body.get("audio_vae")):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "POST /api/model/load requires 'transformer' and 'audio_vae'"},
                )
                return
            if kind == "sample" and not body.get("condition"):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "POST /api/sample requires 'condition'"},
                )
                return

            wait = bool(body.pop("wait", False))
            wait_timeout = body.pop("wait_timeout_s", None)
            job = engine.submit(kind, body)
            if wait:
                job = engine.wait_for(job["id"], timeout=float(wait_timeout) if wait_timeout else None)
                code = HTTPStatus.OK if job and job["status"] == "done" else HTTPStatus.INTERNAL_SERVER_ERROR
                self._send_json(code, job)
                return
            self._send_json(HTTPStatus.ACCEPTED, job)

    return Handler


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Background HTTP API server for SM75 pi-H3 OrbitQuant W4A8")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8195)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=rt._REPO_ROOT / "outputs")
    ap.add_argument("--transformer", type=Path, default=None, help="Optional transformer path to autoload on startup")
    ap.add_argument("--audio-vae", type=Path, default=None, help="Optional audio VAE path to autoload on startup")
    ap.add_argument("--attention", choices=("auto", "int8", "efficient", "triton_fp16", "sdpa"), default="auto")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    engine = EngineState(gpu=args.gpu, out_dir=args.out_dir.resolve())
    if args.transformer and args.audio_vae:
        job = engine.submit(
            "load",
            {
                "transformer": str(args.transformer),
                "audio_vae": str(args.audio_vae),
                "attention": args.attention,
            },
        )
        print(f"[SM75-SRV] Enqueued startup autoload job: {job['id']}", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(
        f"[SM75-SRV] Listening on http://{args.host}:{args.port} | gpu={args.gpu} | out_dir={engine.out_dir}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("[SM75-SRV] Shutting down...", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
