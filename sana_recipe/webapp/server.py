#!/usr/bin/env python3
"""Mobile-friendly FastAPI server for SANA-Video 2.0 5B OmniRef (Blackwell NVFP4->FP8 FastEngine).

Keeps FastNVFP4Engine (NVFP4 cudnn + FP8 + Base Handoff), LTX-2.3 VAE, and SegFormer hot in GPU VRAM
(with Gemma-2-2B-IT hot in CPU/GPU) for ~12s (49f) / ~24s (97f) click-to-video generation on RTX 5090!

Launch:
  export CUDA_HOME=/mnt/share_sang/envs/fasth3
  /mnt/share_sang/envs/fasth3/bin/python -m sana_recipe.webapp.server --port 18088
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import uvicorn
from diffusers import AutoencoderKLLTX2Video
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from insightface.app import FaceAnalysis
from transformers import AutoModelForCausalLM, AutoTokenizer

from sana_recipe.inference.fast_engine import FastNVFP4Engine, fast_sample_dpm2m
from sana_recipe.models import SanaVideo2OmniRef, load_sana_video2_base
from sana_recipe.utils import (
    NEG_PROMPT,
    ReferencePreprocessor,
    decode_ltx_vae,
    encode_gemma_prompt,
    encode_ltx_vae,
    resolve_paths,
    save_mp4_faststart,
)

STATIC_DIR = Path(__file__).parent / "static"
OUTPUT_DIR = Path("/mnt/share_sang/webapp_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_FILE = OUTPUT_DIR / "history.json"

MODEL_CKPTS = {
    "single": "/mnt/share_sang/models/sana2_omniref_v6_s2_joint_720p/step_0600",
    "multi": "/mnt/share_sang/models/sana2_omniref_multi_s2_joint_720p/step_0600",
}

PRESETS = {
    "turbo": dict(precision="nvfp4_fp8", steps=24, cfg_mode="hybrid", teacache=0.05, fp8_sigma=0.88),
    "balanced": dict(precision="nvfp4_fp8", steps=28, cfg_mode="hybrid", teacache=0.05, fp8_sigma=0.88),
    "cinema": dict(precision="fp8", steps=28, cfg_mode="hybrid", teacache=0.0, fp8_sigma=1.01),
}

SAMPLE_REFS = [
    {"id": "woman", "name": "Woman (Brown Hair)", "path": "/mnt/share_sang/datasets/heldout_val_benchmark/refs/val_0706_lPVGu3KskGE_segment_48_ref_face.png"},
    {"id": "man_glasses", "name": "Man (Glasses)", "path": "/mnt/share_sang/datasets/heldout_val_benchmark/refs/val_0029_BqKM_bw8N5A_segment_0_ref_face.png"},
    {"id": "man_suit", "name": "Man (Dark Hair)", "path": "/mnt/share_sang/datasets/heldout_val_benchmark/refs/val_0393_X8oL9H60F4Q_segment_0_ref_face.png"},
]


def _resolve_sample_refs() -> List[dict]:
    """Verify sample ref images exist; fallback to scanning heldout_val_benchmark/refs."""
    out = [s for s in SAMPLE_REFS if Path(s["path"]).is_file()]
    if len(out) < 3:
        ref_dir = Path("/mnt/share_sang/datasets/heldout_val_benchmark/refs")
        if ref_dir.is_dir():
            seen = {s["path"] for s in out}
            for p in sorted(ref_dir.glob("*_ref_face.png")):
                if str(p) not in seen:
                    out.append({"id": f"sample_{len(out)}", "name": f"Sample {len(out)+1}", "path": str(p)})
                    seen.add(str(p))
                    if len(out) >= 4:
                        break
    return out


class InferenceBackend:
    """Single-GPU hot inference manager with serialized job queue."""

    def __init__(self, device: str = "cuda:0") -> None:
        self.device = torch.device(device)
        self.paths = resolve_paths()
        self.ready = False
        self.status_msg = "Initializing models..."
        self.loaded_mode: Optional[str] = None

        self.tok = None
        self.te = None
        self.neg_y = None
        self.neg_m = None
        self.vae = None
        self.preproc = None
        self.face_app = None
        self.engine: Optional[FastNVFP4Engine] = None
        self._model_ref = None
        self._base_ref = None

        self.jobs: Dict[str, dict] = {}
        self.job_queue: "queue.Queue[str]" = queue.Queue()
        self.history: List[dict] = self._load_history()
        self.samples = _resolve_sample_refs()

    def _load_history(self) -> List[dict]:
        if HISTORY_FILE.is_file():
            try:
                items = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
                return [it for it in items if (OUTPUT_DIR / it["filename"]).is_file()][:30]
            except Exception:
                return []
        return []

    def _save_history(self) -> None:
        try:
            HISTORY_FILE.write_text(json.dumps(self.history[:30], indent=2), encoding="utf-8")
        except Exception:
            pass

    def startup(self) -> None:
        t0 = time.perf_counter()
        self.status_msg = "Loading Gemma-2-2B-IT, LTX-2.3 VAE & InsightFace..."
        print(f"[WebApp] {self.status_msg}", flush=True)

        # 1. Keep Gemma-2-2B-IT in CPU RAM (0.5s CPU encode for 60 tokens -> saves 5.2 GB GPU VRAM!)
        self.tok = AutoTokenizer.from_pretrained(self.paths.gemma_dir)
        self.tok.padding_side = "right"
        self.te = (
            AutoModelForCausalLM.from_pretrained(self.paths.gemma_dir, torch_dtype=torch.bfloat16)
            .get_decoder()
            .to("cpu")
            .eval()
        )
        ny, nm = encode_gemma_prompt(self.tok, self.te, NEG_PROMPT, device="cpu")
        self.neg_y = ny.unsqueeze(0).to(self.device, torch.bfloat16)
        self.neg_m = nm.unsqueeze(0).to(self.device, torch.int16)

        # 2. LTX-2.3 VAE (GPU ~1.5GB) + SegFormer (CPU ~0.3GB) + InsightFace (CPU)
        self.vae = (
            AutoencoderKLLTX2Video.from_pretrained(self.paths.vae_dir, subfolder="vae", torch_dtype=torch.bfloat16)
            .to(self.device)
            .eval()
        )
        self.preproc = ReferencePreprocessor(device="cpu", load_face_parser=True)
        self.face_app = FaceAnalysis(name="buffalo_l", root=self.paths.insightface_root, providers=["CPUExecutionProvider"])
        self.face_app.prepare(ctx_id=-1, det_size=(640, 640))

        # 3. Load Single-Ref V6 FastNVFP4Engine + warm up compiled 49f & 97f graphs!
        self._load_engine("single")
        self._warmup_engine()

        self.ready = True
        self.status_msg = "Ready"
        print(
            f"[WebApp] READY in {time.perf_counter()-t0:.1f}s | mode={self.loaded_mode} | "
            f"VRAM={torch.cuda.memory_allocated(self.device)/1e9:.2f} GB",
            flush=True,
        )

        # 4. Start background worker thread
        threading.Thread(target=self._worker_loop, daemon=True).start()

    def _load_engine(self, mode: str) -> None:
        target_mode = "multi" if mode == "multi" else "single"
        if self.loaded_mode == target_mode and self.engine is not None:
            return
        self.status_msg = f"Loading {target_mode} OmniRef checkpoint (NVFP4+FP8)..."
        print(f"[WebApp] {self.status_msg}", flush=True)
        if self.engine is not None:
            del self.engine, self._model_ref, self._base_ref
            self.engine = self._model_ref = self._base_ref = None
            gc.collect()
            torch.cuda.empty_cache()

        ckpt = MODEL_CKPTS[target_mode]
        base = load_sana_video2_base(device=str(self.device), dtype=torch.bfloat16, grad_checkpointing=False)
        model = SanaVideo2OmniRef(base).to(device=self.device, dtype=torch.bfloat16)
        model.load_checkpoint(ckpt)
        model.eval()
        self._base_ref = base
        self._model_ref = model
        self.engine = FastNVFP4Engine(
            model,
            precision="nvfp4_fp8",
            compile_kernels=True,
            enable_base_handoff=True,
            free_bf16_block_weights=True,
            nvfp4_backend="cudnn",
        )
        self.loaded_mode = target_mode

    def _warmup_engine(self) -> None:
        self.status_msg = "Warming up Blackwell NVFP4/FP8 compiled kernels..."
        print(f"[WebApp] {self.status_msg}", flush=True)
        t_w = time.perf_counter()
        rl_dummy = [torch.randn(1, 128, 1, 16, 16, device=self.device, dtype=torch.bfloat16)]
        fe_dummy = torch.randn(1, 1, 512, device=self.device, dtype=torch.bfloat16)
        ts0 = torch.tensor([500.0], device=self.device)
        for lt in (7, 13):  # 49f & 97f
            zt = torch.randn(1, 128, lt, 23, 40, device=self.device, dtype=torch.bfloat16)
            for sp in ("nvfp4", "fp8"):
                _ = self.engine(zt, ts0, self.neg_y, mask=self.neg_m, ref_latents=rl_dummy, face_embs=fe_dummy, id_scale=1.25, step_precision=sp)
                _ = self.engine(zt, ts0, self.neg_y, mask=self.neg_m, step_precision=sp)
            _ = self.engine(zt, ts0, self.neg_y, mask=self.neg_m, use_base=True, step_precision="fp8")
        torch.cuda.synchronize()
        print(f"[WebApp] Warmup done in {time.perf_counter()-t_w:.1f}s", flush=True)

    def enqueue(self, job_cfg: dict) -> str:
        job_id = uuid.uuid4().hex[:10]
        job = {
            "id": job_id,
            "status": "queued",
            "stage": "Queued...",
            "step": 0,
            "total_steps": job_cfg["steps"],
            "progress": 0.0,
            "created_at": time.time(),
            "elapsed_s": 0.0,
            "error": None,
            "result": None,
            "cfg": job_cfg,
        }
        self.jobs[job_id] = job
        self.job_queue.put(job_id)
        return job_id

    def _worker_loop(self) -> None:
        while True:
            job_id = self.job_queue.get()
            job = self.jobs.get(job_id)
            if job is None:
                continue
            try:
                self._run_job(job)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                job["status"] = "failed"
                job["error"] = f"{type(exc).__name__}: {exc}"
                job["stage"] = "Failed"
            finally:
                self.job_queue.task_done()

    def _run_job(self, job: dict) -> None:
        cfg = job["cfg"]
        t_start = time.perf_counter()
        job["status"] = "running"
        job["started_at"] = t_start

        # 1. Ensure right engine loaded (single vs multi)
        req_mode = cfg["mode"]
        if req_mode in ("single", "multi") and self.loaded_mode != req_mode:
            job["stage"] = f"Switching to {req_mode} model..."
            self._load_engine(req_mode)

        # 2. Encode prompt on CPU (~0.5s, 0.0 GB GPU VRAM!)
        job["stage"] = "Encoding prompt..."
        prompt_raw = cfg["prompt"].strip()
        prompt_str = prompt_raw if "motion score:" in prompt_raw else f"{prompt_raw} motion score: 20."
        with torch.inference_mode():
            cy, cm = encode_gemma_prompt(self.tok, self.te, prompt_str, device="cpu")
            cy_g = cy.unsqueeze(0).to(self.device, torch.bfloat16)
            cm_g = cm.unsqueeze(0).to(self.device, torch.int16)

        # 3. Process reference images (SegFormer white-bg head crop + ArcFace + LTX VAE)
        ref_lats, face_embs, clean_ref_urls = [], [], []
        if req_mode != "t2v" and cfg["ref_paths"]:
            job["stage"] = "Analyzing reference face(s)..."
            for r_idx, rp in enumerate(cfg["ref_paths"]):
                bgr = cv2.imread(rp)
                if bgr is None:
                    raise ValueError(f"Could not read image: {rp}")
                faces = self.face_app.get(bgr)
                if faces:
                    best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                    face_embs.append(best.normed_embedding.astype(np.float32))
                    clean = self.preproc.process_face_bgr(bgr, face_bbox=best.bbox, out_size=512)
                else:
                    clean = self.preproc.process_face_bgr(bgr, face_bbox=None, out_size=512)
                crop_name = f"ref_{job['id']}_{r_idx}.jpg"
                cv2.imwrite(str(OUTPUT_DIR / crop_name), clean, [cv2.IMWRITE_JPEG_QUALITY, 90])
                clean_ref_urls.append(f"/outputs/{crop_name}")
                with torch.inference_mode():
                    rl = encode_ltx_vae(self.vae, self.preproc.bgr_to_vae_tensor(clean, device=str(self.device)))
                ref_lats.append(rl.to(self.device, torch.bfloat16))

        femb_g = (
            torch.from_numpy(np.stack(face_embs, axis=0)).unsqueeze(0).to(self.device, torch.bfloat16)
            if face_embs
            else None
        )
        rl_arg = ref_lats if ref_lats else None

        # 4. Run Blackwell NVFP4->FP8 FastEngine sampling with live step callback!
        num_frames = cfg["num_frames"]
        height, width = cfg["height"], cfg["width"]
        lat_t, lat_h, lat_w = (num_frames - 1) // 8 + 1, height // 32, width // 32
        preset = PRESETS[cfg["preset"]]
        # For Multi-Ref, avoid aggressive TeaCache skipping so both faces stay crisp
        tc_thresh = 0.0 if (req_mode == "multi" and cfg["preset"] == "cinema") else preset["teacache"]
        fp8_sigma = 1.01 if preset["precision"] == "fp8" else preset["fp8_sigma"]

        def _on_step(step_idx: int, total_steps: int, mode_lbl: str) -> None:
            job["step"] = step_idx
            job["total_steps"] = total_steps
            job["progress"] = round(0.08 + 0.84 * (step_idx / max(total_steps, 1)), 3)
            job["elapsed_s"] = round(time.perf_counter() - t_start, 1)
            job["stage"] = f"Denoising {step_idx}/{total_steps} ({mode_lbl})"

        job["stage"] = "Starting Blackwell NVFP4→FP8..."
        z_out, stats = fast_sample_dpm2m(
            self.engine,
            lat_shape=(1, 128, lat_t, lat_h, lat_w),
            y_pos=cy_g,
            m_pos=cm_g,
            y_neg=self.neg_y,
            m_neg=self.neg_m,
            ref_latents=rl_arg,
            face_embs=femb_g,
            steps=preset["steps"],
            flow_shift=7.0,
            cfg_mode=preset["cfg_mode"],
            cfg_text=6.5,
            cfg_id=4.4,
            cfg_2nfe=5.0,
            id_scale=cfg["id_scale"],
            handoff_sigma=cfg["handoff_sigma"],
            fp8_polish_sigma=fp8_sigma,
            teacache_thresh=tc_thresh,
            seed=cfg["seed"],
            device=self.device,
            progress_cb=_on_step,
        )

        # 5. Decode LTX-2.3 VAE & export faststart MP4
        job["stage"] = "Decoding 720p video (LTX-2.3 VAE)..."
        job["progress"] = 0.94
        torch.cuda.synchronize()
        t_vae = time.perf_counter()
        with torch.inference_mode():
            vid = decode_ltx_vae(self.vae, z_out.to(torch.bfloat16))
        torch.cuda.synchronize()
        vae_s = round(time.perf_counter() - t_vae, 2)

        filename = f"sana_{job['id']}_{req_mode}_{num_frames}f.mp4"
        out_path = OUTPUT_DIR / filename
        save_mp4_faststart(vid, str(out_path), fps=24)

        # Also save thumbnail poster for mobile gallery
        poster_name = f"sana_{job['id']}_poster.jpg"
        cv2.imwrite(
            str(OUTPUT_DIR / poster_name),
            cv2.cvtColor(vid[len(vid) // 2], cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 86],
        )

        # Quick ArcFace score on middle frame if face ref provided
        arcface_score = None
        if face_embs:
            mid_bgr = cv2.cvtColor(vid[len(vid) // 2], cv2.COLOR_RGB2BGR)
            det = self.face_app.get(mid_bgr)
            if det:
                scores = []
                for emb in face_embs:
                    scores.append(max(float(np.dot(emb, f.normed_embedding)) for f in det))
                arcface_score = round(float(np.mean(scores)), 3)

        total_s = round(time.perf_counter() - t_start, 2)
        res = {
            "id": job["id"],
            "filename": filename,
            "video_url": f"/outputs/{filename}",
            "poster_url": f"/outputs/{poster_name}",
            "ref_urls": clean_ref_urls,
            "prompt": prompt_raw,
            "mode": req_mode,
            "preset": cfg["preset"],
            "frames": num_frames,
            "resolution": f"{width}x{height}",
            "seed": cfg["seed"],
            "dit_s": stats["dit_s"],
            "vae_s": vae_s,
            "total_s": total_s,
            "nfe_exec": stats["nfe_executed"],
            "nfe_total": stats["nfe_total"],
            "arcface": arcface_score,
            "created_at": time.time(),
        }
        job["result"] = res
        job["progress"] = 1.0
        job["elapsed_s"] = total_s
        job["stage"] = f"Done in {total_s:.1f}s!"
        job["status"] = "done"

        self.history.insert(0, res)
        self.history = self.history[:30]
        self._save_history()
        print(
            f"[WebApp] Job {job['id']} DONE in {total_s:.1f}s (DiT={stats['dit_s']}s VAE={vae_s}s) | "
            f"{req_mode} {num_frames}f {cfg['preset']} | ID={arcface_score}",
            flush=True,
        )


backend = InferenceBackend()
app = FastAPI(title="SANA-Video 2.0 OmniRef Studio")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


@app.on_event("startup")
def _on_startup() -> None:
    threading.Thread(target=backend.startup, daemon=True).start()


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html, headers={"Cache-Control": "no-store"})


@app.get("/api/status")
def api_status() -> dict:
    return {
        "ready": backend.ready,
        "status_msg": backend.status_msg,
        "loaded_mode": backend.loaded_mode,
        "queue_size": backend.job_queue.qsize(),
        "samples": [{"id": s["id"], "name": s["name"], "url": f"/api/sample/{s['id']}"} for s in backend.samples],
        "vram_gb": round(torch.cuda.memory_allocated(0) / 1e9, 2) if torch.cuda.is_available() else 0.0,
    }


@app.get("/api/sample/{sample_id}")
def api_sample_img(sample_id: str) -> FileResponse:
    for s in backend.samples:
        if s["id"] == sample_id:
            return FileResponse(s["path"])
    raise HTTPException(status_code=404, detail="Sample not found")


@app.get("/api/history")
def api_history() -> list:
    return backend.history


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str) -> dict:
    job = backend.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    resp = {k: v for k, v in job.items() if k != "cfg"}
    if job["status"] == "running" and "started_at" in job:
        resp["elapsed_s"] = round(time.perf_counter() - job["started_at"], 1)
    return resp


@app.post("/api/generate")
async def api_generate(
    prompt: str = Form(...),
    mode: str = Form("single"),
    preset: str = Form("balanced"),
    num_frames: int = Form(49),
    aspect: str = Form("16:9"),
    seed: int = Form(-1),
    id_scale: float = Form(1.25),
    handoff_sigma: float = Form(0.30),
    sample_ref_0: str = Form(""),
    sample_ref_1: str = Form(""),
    ref_0: Optional[UploadFile] = File(None),
    ref_1: Optional[UploadFile] = File(None),
) -> JSONResponse:
    if not backend.ready:
        raise HTTPException(status_code=503, detail=f"Model still warming up: {backend.status_msg}")
    if preset not in PRESETS:
        raise HTTPException(status_code=400, detail=f"Invalid preset: {preset}")
    if num_frames not in (49, 97):
        num_frames = 49
    if seed < 0:
        seed = int(np.random.randint(1, 999999))

    height, width = (736, 1280) if aspect == "16:9" else (1280, 736)

    # Save uploaded files or resolve sample IDs
    ref_paths: List[str] = []
    sample_map = {s["id"]: s["path"] for s in backend.samples}
    upload_dir = OUTPUT_DIR / "uploads"
    upload_dir.mkdir(exist_ok=True)

    pairs = [(ref_0, sample_ref_0)]
    if mode == "multi":
        pairs.append((ref_1, sample_ref_1))

    if mode != "t2v":
        for idx, (up_file, samp_id) in enumerate(pairs):
            if up_file is not None and up_file.filename:
                ext = Path(up_file.filename).suffix or ".jpg"
                dest = upload_dir / f"up_{uuid.uuid4().hex[:8]}_{idx}{ext}"
                data = await up_file.read()
                dest.write_bytes(data)
                ref_paths.append(str(dest))
            elif samp_id and samp_id in sample_map:
                ref_paths.append(sample_map[samp_id])

        if mode == "single" and len(ref_paths) < 1:
            raise HTTPException(status_code=400, detail="Please upload a reference photo or tap a sample face.")
        if mode == "multi" and len(ref_paths) < 2:
            raise HTTPException(status_code=400, detail="Multi-Ref mode requires 2 reference photos (Left & Right).")

    job_id = backend.enqueue(
        {
            "prompt": prompt,
            "mode": mode,
            "preset": preset,
            "steps": PRESETS[preset]["steps"],
            "num_frames": num_frames,
            "height": height,
            "width": width,
            "seed": seed,
            "id_scale": float(id_scale),
            "handoff_sigma": float(handoff_sigma),
            "ref_paths": ref_paths,
        }
    )
    return JSONResponse({"job_id": job_id, "seed": seed})


def main() -> None:
    p = argparse.ArgumentParser(description="SANA-Video 2.0 OmniRef Mobile WebApp")
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=18088)
    args = p.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
