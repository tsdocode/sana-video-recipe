"""Centralized path & environment resolution for SANA-Video 2.0 recipes."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SanaPaths:
    sana_repo: str
    base_ckpt: str
    vae_dir: str
    gemma_dir: str
    insightface_root: str
    arcface_onnx: str


def resolve_paths() -> SanaPaths:
    model_root = os.environ.get("SANA_MODEL_DIR", "/mnt/share_sang/models/SANA-Video-2.0-5B-720p")
    sana_repo = os.environ.get("SANA_REPO_DIR", "/mnt/share_sang/src/Sana")
    base_ckpt = os.environ.get(
        "SANA_BASE_CKPT",
        str(Path(model_root) / "model" / "checkpoints" / "SANA_Video_2.0_5B_720p.pth"),
    )
    vae_dir = os.environ.get("SANA_VAE_DIR", str(Path(model_root) / "LTX-2.3-Diffusers"))
    gemma_dir = os.environ.get("SANA_GEMMA_DIR", str(Path(model_root) / "gemma-2-2b-it"))
    insightface_root = os.environ.get("INSIGHTFACE_ROOT", "/mnt/share_sang/cache/insightface")
    arcface_onnx = os.environ.get(
        "ARCFACE_ONNX",
        str(Path(insightface_root) / "models" / "buffalo_l" / "w600k_r50.onnx"),
    )
    return SanaPaths(
        sana_repo=sana_repo,
        base_ckpt=base_ckpt,
        vae_dir=vae_dir,
        gemma_dir=gemma_dir,
        insightface_root=insightface_root,
        arcface_onnx=arcface_onnx,
    )


def ensure_sana_on_path(sana_repo: str | None = None) -> str:
    repo = sana_repo or resolve_paths().sana_repo
    if repo and repo not in sys.path:
        sys.path.insert(0, repo)
    return repo
