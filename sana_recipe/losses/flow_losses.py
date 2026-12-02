"""Core Rectified-Flow & Zero-Shift Base-Preservation Losses for SANA-Video 2.0 5B."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def sample_shifted_sigma(
    batch: int,
    device: torch.device,
    flow_shift: float = 3.5,
    logit_std: float = 0.95,
) -> torch.Tensor:
    """Logit-normal rectified-flow timestep sampling with resolution/length flow-shift."""
    u = torch.sigmoid(torch.randn(batch, device=device) * logit_std)
    sigma = (flow_shift * u) / (1.0 + (flow_shift - 1.0) * u)
    return sigma.clamp(1e-4, 1.0 - 1e-4)


def compute_weighted_flow_loss(
    v_pred: torch.Tensor,
    v_target: torch.Tensor,
    subject_mask: Optional[torch.Tensor] = None,
    subject_boost: float = 3.0,
) -> Tuple[torch.Tensor, Optional[float]]:
    """Flow-matching MSE with optional subject/face spatial boost (supports 1..M faces or objects)."""
    sq_err = (v_pred - v_target).pow(2)
    if subject_mask is not None and subject_boost > 0.0:
        weights = 1.0 + subject_boost * subject_mask
        loss = (sq_err * weights).mean() / weights.mean()
        subj_mse = None
        if subject_mask.sum().item() > 0:
            subj_mse = float(((sq_err.mean(dim=1, keepdim=True) * subject_mask).sum() / subject_mask.sum()).item())
        return loss, subj_mse
    return sq_err.mean(), None


def compute_soft_bg_base_loss(
    v_pred: torch.Tensor,
    v_base: torch.Tensor,
    subject_mask: torch.Tensor,
) -> torch.Tensor:
    """Symmetric Soft-BG Frozen Base SANA-2.0 Preservation Loss.

    Applies a dilated + Gaussian-smoothed (1 - M_subject) mask so head/hair/neck/object edges
    blend seamlessly into Stock Base SANA-2.0 lighting & sharpness.
    CRITICAL: Apply IDENTICALLY to BOTH uncond (ref=None) and cond (ref!=None) steps so
    `(v_f - v_t)|_bg == 0` (zero domain-shift / zero color wash during CFG!).
    """
    B_m, C_m, F_m, H_m, W_m = subject_mask.shape
    fm_2d = subject_mask.permute(0, 2, 1, 3, 4).reshape(B_m * F_m, C_m, H_m, W_m)
    fm_soft = F.avg_pool2d(F.max_pool2d(fm_2d, 3, stride=1, padding=1), 3, stride=1, padding=1)
    fm_soft = fm_soft.reshape(B_m, F_m, C_m, H_m, W_m).permute(0, 2, 1, 3, 4)
    bg_w = (1.0 - fm_soft).clamp(0.0, 1.0)
    bg_denom = bg_w.sum().clamp(min=1.0)
    return ((v_pred - v_base).pow(2).mean(dim=1, keepdim=True) * bg_w).sum() / bg_denom
