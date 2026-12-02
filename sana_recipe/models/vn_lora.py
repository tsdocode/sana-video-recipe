"""Clean Domain / Vietnamese Video LoRA wrapper for SANA-Video 2.0 5B.

Designed for Track 3 (Vietnamese Video Fine-Tuning):
- Attaches PEFT LoRA cleanly to SANA-Video 2.0's 32 Attention blocks + optionally 8 Softmax MLPs
  (and optional cross-attn text projections for sharp Vietnamese cultural/language grounding).
- Preserves exact Base SANA-Video 2.0 720p motion physics via `base.disable_adapter()` prior distillation.
- Supports `merge_and_unload()` so a trained Vietnamese Video base can be directly stacked with
  Track 1 (Omni-Ref) or Track 2 (Multi-Ref) to generate reference actors inside authentic VN scenes!
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn


class SanaVideo2DomainLoRA(nn.Module):
    """Domain adaptation LoRA wrapper for SANA-Video 2.0 5B (e.g., Vietnamese Cinema & Streetscapes)."""

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base = base_model

    @property
    def dtype(self) -> torch.dtype:
        return next(self.base.parameters()).dtype

    def _unwrap_base(self) -> nn.Module:
        m = self.base
        if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
            return m.base_model.model
        return m

    def attach_lora(
        self,
        r: int = 64,
        lora_alpha: int = 64,
        lora_dropout: float = 0.0,
        train_softmax_mlp: bool = True,
        train_y_embedder: bool = True,
    ) -> int:
        from peft import LoraConfig, get_peft_model

        for p in self.base.parameters():
            p.requires_grad_(False)

        m = self._unwrap_base()
        target_modules = ["qkv", "proj", "beta_proj", "output_gate", "q_linear", "kv_linear"]
        if train_y_embedder:
            # Fine-tunes Gemma-2-2B-IT -> DiT caption projection for rich Vietnamese vocabulary & idioms
            target_modules.extend(["y_proj.fc1", "y_proj.fc2"])
        if train_softmax_mlp:
            for idx, btype in enumerate(m.block_attention_types):
                if btype == "softmax":
                    target_modules.extend(
                        [
                            f"blocks.{idx}.mlp.gate_proj",
                            f"blocks.{idx}.mlp.up_proj",
                            f"blocks.{idx}.mlp.down_proj",
                        ]
                    )

        lora_cfg = LoraConfig(r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, target_modules=target_modules, bias="none")
        self.base = get_peft_model(self.base, lora_cfg)
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(
            f"[SanaVNLoRA] LoRA r={r} attached | trainable={trainable/1e6:.2f}M / {total/1e6:.1f}M "
            f"({100.0*trainable/total:.2f}%)",
            flush=True,
        )
        return trainable

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        y: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if y.ndim == 3:
            y = y.unsqueeze(1)
        if mask is not None and mask.ndim == 2:
            mask = mask[:, None, None, :]
        return self.base(x.to(self.dtype), timestep, y.to(self.dtype), mask=mask)

    def save_checkpoint(self, save_dir: str) -> None:
        os.makedirs(save_dir, exist_ok=True)
        self.base.save_pretrained(save_dir)

    def load_checkpoint(self, save_dir: str) -> None:
        from peft import PeftModel

        self.base = PeftModel.from_pretrained(self.base, save_dir)

    def merge_into_base(self) -> nn.Module:
        """Fuse domain LoRA permanently into SANA-Video 2.0 weights (e.g. before OmniRef training)."""
        merged = self.base.merge_and_unload()
        self.base = merged
        return merged
