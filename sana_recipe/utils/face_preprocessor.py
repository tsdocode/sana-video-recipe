"""Reference image preprocessing for Single-Ref & Multi-Ref SANA-Video 2.0.

- Face references: SegFormer CelebAMask-HQ (jonathandinu/face-parsing) isolates head+hair+glasses+neck
  onto pure white [255, 255, 255] with auto-tight centering so facial features occupy ~12x12 tokens
  in LTX-2.3's 32x VAE (eliminates background/outfit/exposure copy-paste).
- Object / Scene references: Clean aspect-preserving square canvas on soft white background.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor


def pad_to_square(img: np.ndarray, pad_color: int = 255) -> np.ndarray:
    h, w = img.shape[:2]
    if h == w:
        return img
    if h > w:
        pad = (h - w) // 2
        return cv2.copyMakeBorder(img, 0, 0, pad, h - w - pad, cv2.BORDER_CONSTANT, value=[pad_color] * 3)
    pad = (w - h) // 2
    return cv2.copyMakeBorder(img, pad, w - h - pad, 0, 0, cv2.BORDER_CONSTANT, value=[pad_color] * 3)


class ReferencePreprocessor:
    """Prepares clean 512x512 face (white-bg SegFormer) and object/scene references."""

    def __init__(self, device: str = "cuda:0", load_face_parser: bool = True) -> None:
        self.device = device
        self.proc = None
        self.seg = None
        # CelebAMask-HQ labels: 0=background, 18=cloth -> drop both to prevent outfit/bg leakage
        self.drop_labels = {0, 18}
        if load_face_parser:
            model_id = "jonathandinu/face-parsing"
            self.proc = SegformerImageProcessor.from_pretrained(model_id)
            self.seg = SegformerForSemanticSegmentation.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def process_face_bgr(
        self,
        bgr: np.ndarray,
        face_bbox: np.ndarray | None = None,
        out_size: int = 512,
        crop_scale: float = 1.65,
    ) -> np.ndarray:
        """Segment head+hair+glasses onto pure white [255, 255, 255] and auto-tight center."""
        assert self.seg is not None and self.proc is not None, "Initialize with load_face_parser=True"
        h, w = bgr.shape[:2]
        if face_bbox is not None:
            x1, y1, x2, y2 = [float(v) for v in face_bbox]
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.48
            side = int(round(max(x2 - x1, y2 - y1) * crop_scale))
            half = side // 2
            left, top = max(0, int(cx) - half), max(0, int(cy) - half)
            right, bottom = min(w, int(cx) + half), min(h, int(cy) + half)
            sq = pad_to_square(bgr[top:bottom, left:right], pad_color=255)
        else:
            sq = pad_to_square(bgr, pad_color=255)

        interp = cv2.INTER_AREA if sq.shape[0] > out_size else cv2.INTER_CUBIC
        resized_bgr = cv2.resize(sq, (out_size, out_size), interpolation=interp)
        rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

        inputs = self.proc(images=Image.fromarray(rgb), return_tensors="pt").to(self.device)
        logits = self.seg(**inputs).logits
        up = F.interpolate(logits, size=(out_size, out_size), mode="bilinear", align_corners=False)
        pred = up.argmax(dim=1)[0].cpu().numpy()

        fg = np.ones((out_size, out_size), dtype=np.float32)
        for lbl in self.drop_labels:
            fg[pred == lbl] = 0.0

        if fg.mean() < 0.08:
            fg = (pred != 0).astype(np.float32)
        if fg.mean() < 0.05:
            return resized_bgr

        alpha = cv2.GaussianBlur(fg, (5, 5), 1.0)[..., None]
        white = np.full_like(resized_bgr, 255, dtype=np.float32)
        out = (resized_bgr.astype(np.float32) * alpha + white * (1.0 - alpha)).clip(0, 255).astype(np.uint8)

        # Auto-tight re-center when no bbox was supplied (prevents tiny heads in 32x VAE!)
        if face_bbox is None:
            ys, xs = np.where(fg > 0.5)
            if len(xs) > 64:
                x1, x2 = int(xs.min()), int(xs.max()) + 1
                y1, y2 = int(ys.min()), int(ys.max()) + 1
                bw, bh = x2 - x1, y2 - y1
                if max(bw, bh) < int(0.72 * out_size):
                    side = int(round(max(bw, bh) * 1.24))
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    half = side // 2
                    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
                    sx1, sy1 = max(0, cx - half), max(0, cy - half)
                    sx2, sy2 = min(out_size, cx + half), min(out_size, cy + half)
                    dx1, dy1 = sx1 - (cx - half), sy1 - (cy - half)
                    canvas[dy1 : dy1 + (sy2 - sy1), dx1 : dx1 + (sx2 - sx1)] = out[sy1:sy2, sx1:sx2]
                    out = cv2.resize(canvas, (out_size, out_size), interpolation=cv2.INTER_CUBIC)
        return out

    @staticmethod
    def process_object_or_scene_bgr(bgr: np.ndarray, out_size: int = 512, pad_color: int = 255) -> np.ndarray:
        """Aspect-preserving square resize for non-face object / prop / scene references."""
        sq = pad_to_square(bgr, pad_color=pad_color)
        interp = cv2.INTER_AREA if sq.shape[0] > out_size else cv2.INTER_CUBIC
        return cv2.resize(sq, (out_size, out_size), interpolation=interp)

    @staticmethod
    def bgr_to_vae_tensor(bgr: np.ndarray, device: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=device, dtype=dtype) / 127.5 - 1.0
