"""Differentiable PyTorch ArcFace (buffalo_l w600k_r50.onnx) supporting Single-Face & Multi-Face ID Loss."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn
import torch.nn.functional as F

from sana_recipe.utils.paths import resolve_paths

ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _attr_map(node) -> dict:
    out = {}
    for a in node.attribute:
        if a.type == onnx.AttributeProto.INT:
            out[a.name] = int(a.i)
        elif a.type == onnx.AttributeProto.INTS:
            out[a.name] = [int(v) for v in a.ints]
        elif a.type == onnx.AttributeProto.FLOAT:
            out[a.name] = float(a.f)
        elif a.type == onnx.AttributeProto.FLOATS:
            out[a.name] = [float(v) for v in a.floats]
        elif a.type == onnx.AttributeProto.STRING:
            out[a.name] = a.s.decode("utf-8")
    return out


class DifferentiableArcFace(nn.Module):
    """Bit-exact differentiable PyTorch mirror of InsightFace buffalo_l w600k_r50.onnx."""

    def __init__(self, onnx_path: str | None = None) -> None:
        super().__init__()
        path = onnx_path or resolve_paths().arcface_onnx
        m = onnx.load(path)
        self.input_name = m.graph.input[0].name
        self.output_name = m.graph.output[0].name

        self._buf_names = {}
        for idx, init in enumerate(m.graph.initializer):
            bname = f"w_{idx}"
            arr = numpy_helper.to_array(init).copy()
            self.register_buffer(bname, torch.from_numpy(arr).float(), persistent=True)
            self._buf_names[init.name] = bname

        self.ops = [(n.op_type, list(n.input), list(n.output), _attr_map(n)) for n in m.graph.node]
        self.eval()

    def forward(self, rgb_112: torch.Tensor) -> torch.Tensor:
        env = {self.input_name: rgb_112.float()}

        def get(name: str):
            return env[name] if name in env else getattr(self, self._buf_names[name])

        for op, ins, outs, attrs in self.ops:
            if op == "Conv":
                x, w = get(ins[0]), get(ins[1])
                b = get(ins[2]) if len(ins) > 2 else None
                strides = tuple(attrs.get("strides", [1, 1]))
                pads = attrs.get("pads", [0, 0, 0, 0])
                dilations = tuple(attrs.get("dilations", [1, 1]))
                group = int(attrs.get("group", 1))
                if pads[0] == pads[2] and pads[1] == pads[3]:
                    env[outs[0]] = F.conv2d(x, w, b, stride=strides, padding=(pads[0], pads[1]), dilation=dilations, groups=group)
                else:
                    env[outs[0]] = F.conv2d(F.pad(x, (pads[1], pads[3], pads[0], pads[2])), w, b, stride=strides, padding=0, dilation=dilations, groups=group)
            elif op == "BatchNormalization":
                x, scale, bias, mean, var = get(ins[0]), get(ins[1]), get(ins[2]), get(ins[3]), get(ins[4])
                env[outs[0]] = F.batch_norm(x, mean, var, scale, bias, training=False, eps=float(attrs.get("epsilon", 1e-5)))
            elif op == "PRelu":
                env[outs[0]] = F.prelu(get(ins[0]), get(ins[1]).reshape(-1))
            elif op == "Add":
                env[outs[0]] = get(ins[0]) + get(ins[1])
            elif op == "Flatten":
                env[outs[0]] = torch.flatten(get(ins[0]), start_dim=int(attrs.get("axis", 1)))
            elif op == "Gemm":
                a, b = get(ins[0]), get(ins[1])
                c = get(ins[2]) if len(ins) > 2 else None
                env[outs[0]] = F.linear(a, b, c) if attrs.get("transB", 0) else F.linear(a, b.t(), c)
            else:
                raise NotImplementedError(f"Unsupported ONNX op: {op}")

        return F.normalize(env[self.output_name].float(), dim=-1)


def align_face_differentiable(
    img_bchw: torch.Tensor,
    norm_kps: Optional[np.ndarray] = None,
    norm_bbox: Optional[np.ndarray] = None,
    jitter: float = 0.0,
) -> torch.Tensor:
    """Differentiably warp/crop face from [1, 3, H, W] in [-1, 1] -> [1, 3, 112, 112] in [-1, 1]."""
    _, _, H, W = img_bchw.shape
    device = img_bchw.device

    if norm_kps is not None:
        src_pts = np.asarray(norm_kps, dtype=np.float32).copy()
        src_pts[:, 0] *= W
        src_pts[:, 1] *= H
        dst_pts = ARCFACE_DST_112.copy()
        if jitter > 0.0:
            sc = float(np.random.uniform(1.0 - jitter * 3.0, 1.0 + jitter * 3.0))
            dx = float(np.random.uniform(-jitter * 112.0, jitter * 112.0))
            dy = float(np.random.uniform(-jitter * 112.0, jitter * 112.0))
            dst_pts = (dst_pts - 56.0) * sc + 56.0 + np.array([dx, dy], dtype=np.float32)

        M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
        if M is not None:
            M3 = np.vstack([M, [0.0, 0.0, 1.0]]).astype(np.float64)
            M_inv = np.linalg.inv(M3)
            T_dst_to_px = np.array([[56.0, 0.0, 56.0], [0.0, 56.0, 56.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            T_px_to_src = np.array([[2.0 / W, 0.0, -1.0], [0.0, 2.0 / H, -1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            theta_np = (T_px_to_src @ M_inv @ T_dst_to_px)[:2, :].astype(np.float32)
            theta = torch.from_numpy(theta_np).unsqueeze(0).to(device=device, dtype=torch.float32)
            grid = F.affine_grid(theta, size=(1, 3, 112, 112), align_corners=False)
            return F.grid_sample(img_bchw.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)

    nx0, ny0, nx1, ny1 = [float(v) for v in norm_bbox]
    cx, cy = (nx0 + nx1) * 0.5, (ny0 + ny1) * 0.5
    bw, bh = (nx1 - nx0), (ny1 - ny0)
    if jitter > 0.0:
        cx += float(np.random.uniform(-jitter * bw, jitter * bw))
        cy += float(np.random.uniform(-jitter * bh, jitter * bh))
    theta = torch.tensor(
        [[[bw * 1.15, 0.0, 2.0 * cx - 1.0], [0.0, bh * 1.15, 2.0 * cy - 1.0]]],
        device=device,
        dtype=torch.float32,
    )
    grid = F.affine_grid(theta, size=(1, 3, 112, 112), align_corners=False)
    return F.grid_sample(img_bchw.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)


def multi_face_arcface_loss(
    arcface: DifferentiableArcFace,
    dec_rgb_bchw: torch.Tensor,
    target_faces: Sequence[dict],
    jitter: float = 0.012,
) -> Tuple[torch.Tensor, float]:
    """Compute average (1 - cos_sim) across 1..M detected target faces in a single decoded frame.

    Each item in `target_faces` holds:
        {"emb": Tensor[512], "kps": Optional[Tensor[5, 2]], "bbox": Optional[Tensor[4]]}
    """
    losses = []
    cos_vals = []
    device = dec_rgb_bchw.device
    for tf in target_faces:
        kps = tf.get("kps")
        bbox = tf.get("bbox")
        emb = tf.get("emb")
        if emb is None or (kps is None and bbox is None):
            continue
        kps_np = kps.detach().cpu().numpy() if torch.is_tensor(kps) else kps
        bb_np = bbox.detach().cpu().numpy() if torch.is_tensor(bbox) else bbox
        crop = align_face_differentiable(dec_rgb_bchw, norm_kps=kps_np, norm_bbox=bb_np, jitter=jitter)
        pred_e = arcface(crop)
        tgt_e = F.normalize(emb.view(1, 512).to(device=device, dtype=torch.float32), dim=-1)
        cos_sim = (pred_e * tgt_e).sum(dim=-1).mean()
        losses.append(1.0 - cos_sim)
        cos_vals.append(float(cos_sim.item()))
    if not losses:
        return torch.tensor(0.0, device=device), 0.0
    return torch.stack(losses).mean(), float(np.mean(cos_vals))
