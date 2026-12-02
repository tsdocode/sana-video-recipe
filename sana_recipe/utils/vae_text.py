"""LTX-2.3 VAE encode/decode, Gemma-2-2B-IT prompt encoding, flow-shift schedule, and MP4 export."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Tuple

import imageio
import numpy as np
import torch
from diffusers import AutoencoderKLLTX2Video

NEG_PROMPT = (
    "A chaotic sequence with misshapen, deformed limbs in heavy motion blur, sudden disappearance, "
    "jump cuts, jerky movements, rapid shot changes, frames out of sync, inconsistent character shapes, "
    "temporal artifacts, jitter, and ghosting effects, creating a disorienting visual experience."
)

CHI_PROMPT = "\n".join(
    [
        'Given a user prompt, generate an "Enhanced prompt" that provides detailed visual descriptions suitable for image generation. Evaluate the level of detail in the user prompt:',
        "- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, and spatial relationships to create vivid and concrete scenes.",
        "- If the prompt is already detailed, refine and enhance the existing details slightly without overcomplicating.",
        "Here are examples of how to transform or refine prompts:",
        "- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat curled up in a round shape, sleeping peacefully on a warm sunny windowsill, surrounded by pots of blooming red flowers.",
        "- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring glowing street lamps, a diverse crowd of people in colorful clothing, and a double-decker bus passing by towering glass skyscrapers.",
        "Please generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:",
        "User Prompt: ",
    ]
)


@torch.no_grad()
def encode_ltx_vae(vae: AutoencoderKLLTX2Video, x_bcthw: torch.Tensor) -> torch.Tensor:
    """Encode RGB video/image tensor [B, 3, T, H, W] in [-1, 1] -> normalized LTX-2.3 latents."""
    posterior = vae.encode(x_bcthw.to(device=vae.device, dtype=vae.dtype)).latent_dist
    z = posterior.mode()
    latents_mean = vae.latents_mean.view(1, -1, 1, 1, 1).to(z.device, z.dtype)
    latents_std = vae.latents_std.view(1, -1, 1, 1, 1).to(z.device, z.dtype)
    z = (z - latents_mean) * vae.config.scaling_factor / latents_std
    return z.to(torch.bfloat16)


@torch.no_grad()
def decode_ltx_vae(vae: AutoencoderKLLTX2Video, z: torch.Tensor) -> np.ndarray:
    """Decode normalized LTX-2.3 latents [1, 128, F, H, W] -> uint8 RGB array [T, H, W, 3]."""
    latents_mean = vae.latents_mean.view(1, -1, 1, 1, 1).to(z.device, z.dtype)
    latents_std = vae.latents_std.view(1, -1, 1, 1, 1).to(z.device, z.dtype)
    z = z * latents_std / vae.config.scaling_factor + latents_mean
    samples = vae.decode(z.to(vae.dtype), temb=None, return_dict=False)[0]
    vid = samples[0].float().clamp(-1, 1).add(1.0).mul(127.5).byte().permute(1, 2, 3, 0).cpu().numpy()
    return vid


@torch.no_grad()
def encode_gemma_prompt(
    tokenizer,
    text_encoder,
    prompt: str,
    max_len: int = 300,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode English or Vietnamese prompt with Gemma-2-2B-IT using SANA-Video 2.0's CHI_PROMPT."""
    full = CHI_PROMPT + prompt
    num_chi = len(tokenizer.encode(CHI_PROMPT))
    max_all = num_chi + max_len - 2
    tok = tokenizer([full], max_length=max_all, padding="max_length", truncation=True, return_tensors="pt").to(device)
    select_index = [0] + list(range(-max_len + 1, 0))
    emb = text_encoder(tok.input_ids, tok.attention_mask)[0][:, select_index]  # [1, 300, 2304]
    mask = tok.attention_mask[:, select_index].to(torch.int16)  # [1, 300]
    return emb[0].to(torch.bfloat16).cpu(), mask[0].cpu()


def get_shifted_sigmas(steps: int, flow_shift: float, device: torch.device) -> torch.Tensor:
    """Rectified-flow shifted sigma schedule: sigma(t) = s*t / (1 + (s-1)*t)."""
    t = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
    sigmas = (flow_shift * t) / (1.0 + (flow_shift - 1.0) * t)
    sigmas[-1] = 0.0
    return sigmas


def save_mp4_faststart(frames_rgb: np.ndarray, out_path: str | Path, fps: int = 24, crf: int = 17) -> None:
    """Write browser-playable H.264 yuv420p MP4 with +faststart."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_suffix(".raw.mp4")
    imageio.mimsave(str(raw), list(frames_rgb), fps=fps, codec="libx264", quality=8)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(raw),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(crf),
            "-movflags",
            "+faststart",
            str(out),
        ],
        check=True,
    )
    if raw.exists():
        os.remove(raw)
