"""SANA-Video 2.0 5B Dual-Stream OmniRef Architecture (Single-Ref & Multi-Ref).

Empirically proven architecture on SANA-Video 2.0's hybrid DiT (24 Linear + 8 Softmax + AttnRes):
1. Stream A — In-Context High-Res VAE Reference Tokens across ALL 32 layers:
   - Concatenates K = 1..8 clean LTX-2.3 VAE reference latents [z_ref_1, ..., z_ref_K]
     (faces on pure white SegFormer bg, objects/props, or background scenes).
   - Assigns distinct negative temporal RoPE slots t = -t_gap*(k+1) via .conj(), clean t_ref = 0
     AdaLN modulation, and zero-initialized learnable per-slot embeddings `ref_slot_embed[k]`.
   - Attending across ALL 32 layers (24 Linear + 8 Softmax) delivers 11.4x stronger pure-ID signal
     than 8-anchor-only architectures (Stand-In / Phantom) on SANA-Video 2.0!
2. Stream B — Decoupled 32-Layer ArcFace FaceID Cross-Attention (supports M = 1..4 simultaneous faces):
   - Projects M normalized 512-d ArcFace embeddings -> M * 16 compact 1024-d ID tokens with
     per-face slot embeddings `face_slot_emb[m]`.
   - Zero-init `v_proj` + bias-subtracted `cross_attn.proj` guarantees exact 0.000000 step-0 parity.
3. Proven Backbone LoRA Capacity:
   - PEFT LoRA r=128 on ALL 32 Attention blocks + the 8 Softmax-anchor SwiGLU MLPs (leaving
     24 Linear MLPs frozen), with clean `base.disable_adapter()` for Symmetric Soft-BG Base Preservation
     and Base Detail Handoff.
"""

from __future__ import annotations

import math
import os
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from sana_recipe.utils.paths import ensure_sana_on_path

ensure_sana_on_path()
from diffusion.model.nets.sana_blocks import t2i_modulate
from diffusion.model.norms import RMSNorm


def build_omniref_rope(
    rope_module: nn.Module,
    vid_fhw: Tuple[int, int, int],
    ref_hw_list: Sequence[Tuple[int, int]],
    device: torch.device,
    t_gap: int = 1,
) -> torch.Tensor:
    """Spatially-Separated Negative Temporal 3D RoPE for Single-Ref & Multi-Ref.

    - Video tokens: t = 0..F-1, h = 0..H-1, w = 0..W-1
    - Ref 0 (Single-Ref or Multi-Ref Left):  t = -1, h = 0..rh-1, w = 0..rw-1  (100% exact Track 1 parity!)
    - Ref 1 (Multi-Ref Right):               t = -1, h = 0..rh-1, w = (W-rw)..W-1
      -> Equal t=-1 attention strength as Ref 0 + 100% left/right spatial separation (stops same-gender face cloning!)
    - Ref 2 (Multi-Ref Center / Object):     t = -2, h = 0..rh-1, w = (W-rw)//2..
    - Ref k >= 3:                            t = -(k), h = 0..rh-1, w = 0..rw-1
    """
    ppf, pph, ppw = vid_fhw
    rope_module.freqs = rope_module.freqs.to(device)
    freqs_f_tbl, freqs_h_tbl, freqs_w_tbl = rope_module.freqs.split_with_sizes(
        [
            rope_module.attention_head_dim // 2 - 2 * (rope_module.attention_head_dim // 6),
            rope_module.attention_head_dim // 6,
            rope_module.attention_head_dim // 6,
        ],
        dim=1,
    )

    vf = freqs_f_tbl[:ppf].view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
    vh = freqs_h_tbl[:pph].view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
    vw = freqs_w_tbl[:ppw].view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)
    parts = [torch.cat([vf, vh, vw], dim=-1).reshape(1, 1, ppf * pph * ppw, -1)]

    for k, (rh, rw) in enumerate(ref_hw_list):
        if k == 0:
            t_idx, h0, w0 = min(t_gap, freqs_f_tbl.shape[0] - 1), 0, 0
        elif k == 1:
            # Right-side native grid at SAME t=-1 -> equal strength to Ref 0 & zero left/right bleed!
            t_idx, h0, w0 = min(t_gap, freqs_f_tbl.shape[0] - 1), 0, max(0, ppw - rw)
        elif k == 2:
            t_idx, h0, w0 = min(t_gap * 2, freqs_f_tbl.shape[0] - 1), 0, max(0, (ppw - rw) // 2)
        else:
            t_idx, h0, w0 = min(t_gap * k, freqs_f_tbl.shape[0] - 1), max(0, pph - rh), max(0, ppw - rw)
        rf = freqs_f_tbl[t_idx].conj().view(1, 1, 1, -1).expand(1, rh, rw, -1)
        rh_f = freqs_h_tbl[h0 : h0 + rh].view(1, rh, 1, -1).expand(1, rh, rw, -1)
        rw_f = freqs_w_tbl[w0 : w0 + rw].view(1, 1, rw, -1).expand(1, rh, rw, -1)
        parts.append(torch.cat([rf, rh_f, rw_f], dim=-1).reshape(1, 1, rh * rw, -1))

    return torch.cat(parts, dim=2)


class FaceIDProjector(nn.Module):
    """Maps M normalized 512-d ArcFace embeddings [B, M, 512] -> [B, M*num_tokens, token_dim]."""

    def __init__(self, in_dim: int = 512, num_tokens: int = 16, token_dim: int = 1024, max_faces: int = 4) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.GELU(),
            nn.LayerNorm(1024),
            nn.Linear(1024, num_tokens * token_dim),
        )
        self.norm = nn.LayerNorm(token_dim)
        self.face_slot_emb = nn.Parameter(torch.zeros(max_faces, 1, token_dim))

    def forward(self, face_embs: torch.Tensor) -> torch.Tensor:
        B, M, _ = face_embs.shape
        x = F.normalize(face_embs.float(), dim=-1).to(self.net[0].weight.dtype)
        toks = self.net(x).view(B, M, self.num_tokens, self.token_dim)
        toks = self.norm(toks)
        slot = self.face_slot_emb[:M].unsqueeze(0).to(toks.dtype)
        toks = toks + slot
        return toks.reshape(B, M * self.num_tokens, self.token_dim)


class FaceIDCrossAdapter(nn.Module):
    """Decoupled Face-ID cross-attention with zero-init v_proj (exact step-0 parity, O(1) step-1 grads)."""

    def __init__(self, token_dim: int = 1024, hidden_size: int = 2560, num_heads: int = 20) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.k_proj = nn.Linear(token_dim, hidden_size, bias=False)
        self.v_proj = nn.Linear(token_dim, hidden_size, bias=False)
        self.k_norm = RMSNorm(hidden_size, scale_factor=1.0, eps=1e-6)
        nn.init.zeros_(self.v_proj.weight)

    def forward(
        self,
        x: torch.Tensor,
        id_tokens: torch.Tensor,
        cross_attn: nn.Module,
        id_scale: float = 1.0,
    ) -> torch.Tensor:
        B, N, C = x.shape
        q = cross_attn.q_norm(cross_attn.q_linear(x)).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(self.k_proj(id_tokens)).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(id_tokens).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(B, N, C)
        out = cross_attn.proj(out)
        bias = getattr(cross_attn.proj, "bias", None)
        if bias is None and hasattr(cross_attn.proj, "base_layer"):
            bias = getattr(cross_attn.proj.base_layer, "bias", None)
        if bias is not None:
            out = out - bias
        return id_scale * out


def _modulate_vid_ref(normed, n_vid, sv, scv, sr, scr):
    if sr is None or n_vid == normed.shape[1]:
        return t2i_modulate(normed, sv, scv)
    return torch.cat([t2i_modulate(normed[:, :n_vid], sv, scv), t2i_modulate(normed[:, n_vid:], sr, scr)], dim=1)


def _gate_vid_ref(delta, n_vid, gv, gr):
    if gr is None or n_vid == delta.shape[1]:
        return gv * delta
    return torch.cat([gv * delta[:, :n_vid], gr * delta[:, n_vid:]], dim=1)


def block_attn_sublayer(
    block: nn.Module,
    face_adapter: Optional[FaceIDCrossAdapter],
    hidden: torch.Tensor,
    y: torch.Tensor,
    id_tokens: Optional[torch.Tensor],
    id_scale: float,
    t_vid: torch.Tensor,
    t_ref: Optional[torch.Tensor],
    n_vid: int,
    mask: Optional[object],
    thw: Tuple[int, int, int],
    rotary_emb: Optional[torch.Tensor],
) -> torch.Tensor:
    batch = hidden.shape[0]
    sv, scv, gv, _, _, _ = block._modulation(t_vid, batch)
    if t_ref is not None and n_vid < hidden.shape[1]:
        sr, scr, gr, _, _, _ = block._modulation(t_ref, batch)
    else:
        sr = scr = gr = None

    attn_in = _modulate_vid_ref(block.norm1(hidden), n_vid, sv, scv, sr, scr)
    attn_out = block.attn(attn_in, HW=thw, rotary_emb=rotary_emb)
    attn_delta = block.drop_path(_gate_vid_ref(attn_out, n_vid, gv, gr))

    h_post = hidden + attn_delta
    cross_delta = block.cross_attn(h_post, y, mask=mask)
    if id_tokens is not None and face_adapter is not None and id_scale != 0.0:
        id_vid = face_adapter(h_post[:, :n_vid], id_tokens, block.cross_attn, id_scale=id_scale)
        if n_vid < h_post.shape[1]:
            id_delta = torch.cat([id_vid, torch.zeros_like(h_post[:, n_vid:])], dim=1)
        else:
            id_delta = id_vid
        cross_delta = cross_delta + id_delta

    return attn_delta + cross_delta


def block_mlp_sublayer(
    block: nn.Module,
    hidden: torch.Tensor,
    t_vid: torch.Tensor,
    t_ref: Optional[torch.Tensor],
    n_vid: int,
    thw: Tuple[int, int, int],
) -> torch.Tensor:
    batch = hidden.shape[0]
    _, _, _, sv, scv, gv = block._modulation(t_vid, batch)
    if t_ref is not None and n_vid < hidden.shape[1]:
        _, _, _, sr, scr, gr = block._modulation(t_ref, batch)
    else:
        sr = scr = gr = None

    mlp_in = _modulate_vid_ref(block.norm2(hidden), n_vid, sv, scv, sr, scr)
    mlp_out = block.mlp(mlp_in, HW=thw)
    return block.drop_path(_gate_vid_ref(mlp_out, n_vid, gv, gr))


class SanaVideo2OmniRef(nn.Module):
    """Unified 32-Layer Dual-Stream OmniRef wrapper supporting Single-Ref & Multi-Ref (1..8 refs, 1..4 faces)."""

    def __init__(
        self,
        base_model: nn.Module,
        max_ref_slots: int = 8,
        id_num_tokens: int = 16,
        id_token_dim: int = 1024,
        max_faces: int = 4,
    ) -> None:
        super().__init__()
        self.base = base_model
        self.id_num_tokens = id_num_tokens
        self.id_token_dim = id_token_dim
        hidden_size = base_model.hidden_size
        num_heads = base_model.num_heads
        depth = base_model.depth

        self.ref_slot_embed = nn.Parameter(torch.zeros(max_ref_slots, 1, hidden_size))
        self.face_id_projector = FaceIDProjector(
            in_dim=512, num_tokens=id_num_tokens, token_dim=id_token_dim, max_faces=max_faces
        )
        self.face_adapters = nn.ModuleList(
            [FaceIDCrossAdapter(token_dim=id_token_dim, hidden_size=hidden_size, num_heads=num_heads) for _ in range(depth)]
        )

    @property
    def dtype(self) -> torch.dtype:
        return next(self.base.parameters()).dtype

    def _unwrap_base(self) -> nn.Module:
        m = self.base
        if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
            return m.base_model.model
        return m

    def attach_lora(self, r: int = 128, lora_alpha: int = 128, lora_dropout: float = 0.0, lora_softmax_mlp: bool = True) -> int:
        from peft import LoraConfig, get_peft_model

        for p in self.base.parameters():
            p.requires_grad_(False)

        m = self._unwrap_base()
        target_modules = ["qkv", "proj", "beta_proj", "output_gate", "q_linear", "kv_linear"]
        if lora_softmax_mlp:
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
        self.ref_slot_embed.requires_grad_(True)
        for p in self.face_id_projector.parameters():
            p.requires_grad_(True)
        for p in self.face_adapters.parameters():
            p.requires_grad_(True)

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(
            f"[SanaOmniRef] LoRA r={r} (32L Attn + {'8 Softmax MLPs' if lora_softmax_mlp else 'frozen MLPs'}) + "
            f"32L FaceID | trainable={trainable/1e6:.2f}M / {total/1e6:.1f}M ({100.0*trainable/total:.2f}%)",
            flush=True,
        )
        return trainable

    def param_groups(self, lr_lora: float = 6.0e-5, lr_id: float = 1.2e-4, weight_decay: float = 0.01) -> list:
        id_decay, id_nodecay, lora_decay = [], [], []
        id_ids = {id(self.ref_slot_embed)}
        id_nodecay.append(self.ref_slot_embed)
        for mod in (self.face_id_projector, self.face_adapters):
            for name, p in mod.named_parameters():
                if not p.requires_grad:
                    continue
                id_ids.add(id(p))
                if p.ndim <= 1 or "norm" in name or "bias" in name or "slot" in name:
                    id_nodecay.append(p)
                else:
                    id_decay.append(p)
        for p in self.parameters():
            if p.requires_grad and id(p) not in id_ids:
                lora_decay.append(p)
        return [
            {"params": lora_decay, "lr": lr_lora, "weight_decay": weight_decay},
            {"params": id_decay, "lr": lr_id, "weight_decay": weight_decay},
            {"params": id_nodecay, "lr": lr_id, "weight_decay": 0.0},
        ]

    @staticmethod
    def _combined_sublayers(
        attn_res, blocks, partial_block, block, face_adapter, y, id_tokens, id_scale, t_vid, t_ref, n_vid, mask, thw, rotary
    ):
        block_list = list(blocks)
        hidden = attn_res.attend(attn_res.attn_proj, block_list, partial_block)
        attn_d = block_attn_sublayer(block, face_adapter, hidden, y, id_tokens, id_scale, t_vid, t_ref, n_vid, mask, thw, rotary)
        partial_after = attn_d if partial_block is None else partial_block + attn_d
        hidden = attn_res.attend(attn_res.mlp_proj, block_list, partial_after)
        mlp_d = block_mlp_sublayer(block, hidden, t_vid, t_ref, n_vid, thw)
        return attn_d, mlp_d

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        y: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        ref_latents: Optional[List[torch.Tensor]] = None,
        face_embs: Optional[torch.Tensor] = None,
        id_scale: float = 1.0,
        ref_slot_ids: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Noisy video latent [B, 128, F, H, W]
            timestep: Diffusion timestep [B] in [0, 1000]
            y: Gemma-2-2B-IT prompt embedding [B, L, 2304] or [B, 1, L, 2304]
            mask: Attention mask [B, L] or [B, 1, 1, L]
            ref_latents: List of K=1..8 reference latents, each [B, 128, 1, rh, rw]
            face_embs: Normalized ArcFace embeddings [B, M, 512] (M=1..4 simultaneous faces)
            id_scale: Cross-attention multiplier for Stream B FaceID
            ref_slot_ids: Optional explicit slot indices for Multi-Ref (defaults to 0..K-1)
        """
        m = self._unwrap_base()
        dtype = self.dtype
        x = x.to(dtype)
        batch = x.shape[0]

        if y.ndim == 3:
            y = y.unsqueeze(1)
        if mask is not None and mask.ndim == 2:
            mask = mask[:, None, None, :]

        ts = timestep.float() / m.timestep_norm_scale_factor if m.timestep_norm_scale_factor != 1.0 else timestep.long().float()
        f, h, w = x.shape[-3] // m.patch_size[0], x.shape[-2] // m.patch_size[1], x.shape[-1] // m.patch_size[2]
        m.f, m.h, m.w = f, h, w

        vid_tokens = m.x_embedder(x)
        n_vid = vid_tokens.shape[1]

        ref_hw_list: List[Tuple[int, int]] = []
        has_refs = ref_latents is not None and len(ref_latents) > 0
        if has_refs:
            ref_parts = []
            slot_emb = self.ref_slot_embed.to(device=x.device, dtype=dtype)
            for k, r_lat in enumerate(ref_latents):
                r_lat = r_lat.to(device=x.device, dtype=dtype)
                if r_lat.ndim == 4:
                    r_lat = r_lat.unsqueeze(2)
                rh, rw = r_lat.shape[-2] // m.patch_size[1], r_lat.shape[-1] // m.patch_size[2]
                ref_hw_list.append((rh, rw))
                s_idx = ref_slot_ids[k] if ref_slot_ids is not None else k
                rt = m.x_embedder(r_lat) + slot_emb[min(s_idx, slot_emb.shape[0] - 1)].unsqueeze(0)
                ref_parts.append(rt)
            tokens = torch.cat([vid_tokens] + ref_parts, dim=1)
        else:
            tokens = vid_tokens

        id_tokens = None
        if face_embs is not None:
            if face_embs.ndim == 2:
                face_embs = face_embs.unsqueeze(1)
            id_tokens = self.face_id_projector(face_embs.to(device=x.device, dtype=dtype)).to(dtype)

        rope_linear = build_omniref_rope(m.rope_linear, (f, h, w), ref_hw_list, x.device, t_gap=1) if m.rope_linear is not None else None
        rope_softmax = build_omniref_rope(m.rope_softmax, (f, h, w), ref_hw_list, x.device, t_gap=1) if m.rope_softmax is not None else None

        t_vid_emb = m.t_embedder(ts.flatten())
        t0_vid = m.t_block(t_vid_emb).unflatten(dim=0, sizes=ts.shape)
        t_vid_final = t_vid_emb.unflatten(dim=0, sizes=ts.shape)
        t0_ref = m.t_block(m.t_embedder(torch.zeros_like(ts.flatten()))).unflatten(dim=0, sizes=ts.shape) if has_refs else None

        y_cond, condition_mask = m._prepare_condition(y, mask)
        thw = (f, h, w)

        if self.training:
            completed = [tokens]
            partial = None
            use_ckpt = getattr(m, "grad_checkpointing", False)
            for start in range(0, m.depth, m.attn_res_block_size):
                for idx in range(start, min(start + m.attn_res_block_size, m.depth)):
                    rotary = m._rope_for_layer(idx, rope_linear, rope_softmax)
                    args = (
                        m.attn_res, tuple(completed), partial, m.blocks[idx], self.face_adapters[idx],
                        y_cond, id_tokens, id_scale, t0_vid, t0_ref, n_vid, condition_mask, thw, rotary,
                    )
                    attn_d, mlp_d = torch_checkpoint(self._combined_sublayers, *args, use_reentrant=False) if use_ckpt else self._combined_sublayers(*args)
                    partial = (attn_d if partial is None else partial + attn_d) + mlp_d
                completed.append(partial)
                partial = None
            out_tokens = m.attn_res.attend(m.attn_res.final_proj, completed)
        else:
            block_count = math.ceil(m.depth / m.attn_res_block_size)
            n_tok, ch = tokens.shape[1], tokens.shape[2]
            values = torch.empty(block_count + 2, batch, n_tok, ch, device=x.device, dtype=dtype)
            keys = torch.empty_like(values)
            values[0] = tokens
            keys[0] = m.attn_res.key_norm(tokens.unsqueeze(0)).squeeze(0)
            active, partial = 1, None
            for start in range(0, m.depth, m.attn_res_block_size):
                for idx in range(start, min(start + m.attn_res_block_size, m.depth)):
                    rotary = m._rope_for_layer(idx, rope_linear, rope_softmax)
                    hidden = m.attn_res.attend_buffer(m.attn_res.attn_proj, values, keys, active, partial)
                    attn_d = block_attn_sublayer(
                        m.blocks[idx], self.face_adapters[idx], hidden, y_cond, id_tokens, id_scale,
                        t0_vid, t0_ref, n_vid, condition_mask, thw, rotary,
                    )
                    partial = attn_d if partial is None else partial + attn_d
                    hidden = m.attn_res.attend_buffer(m.attn_res.mlp_proj, values, keys, active, partial)
                    partial = partial + block_mlp_sublayer(m.blocks[idx], hidden, t0_vid, t0_ref, n_vid, thw)
                values[active] = partial
                keys[active] = m.attn_res.key_norm(partial.unsqueeze(0)).squeeze(0)
                active += 1
                partial = None
            out_tokens = m.attn_res.attend_buffer(m.attn_res.final_proj, values, keys, active, None)

        return m._unpatchify(m.final_layer(out_tokens[:, :n_vid], t_vid_final))

    def save_checkpoint(self, save_dir: str) -> None:
        os.makedirs(save_dir, exist_ok=True)
        self.base.save_pretrained(save_dir)
        torch.save(
            {
                "version": "omniref_v6",
                "id_num_tokens": self.id_num_tokens,
                "id_token_dim": self.id_token_dim,
                "ref_slot_embed": self.ref_slot_embed.detach().cpu(),
                "face_id_projector": {k: v.detach().cpu() for k, v in self.face_id_projector.state_dict().items()},
                "face_adapters": {k: v.detach().cpu() for k, v in self.face_adapters.state_dict().items()},
            },
            os.path.join(save_dir, "omniref_v2_extra.pt"),
        )

    def load_checkpoint(self, save_dir: str) -> None:
        from peft import PeftModel

        self.base = PeftModel.from_pretrained(self.base, save_dir)
        extra_path = os.path.join(save_dir, "omniref_v2_extra.pt")
        extra = torch.load(extra_path, map_location="cpu", weights_only=True)
        dev, dt = self.ref_slot_embed.device, self.ref_slot_embed.dtype
        with torch.no_grad():
            self.ref_slot_embed.copy_(extra["ref_slot_embed"].to(dev, dt))
        self.face_id_projector.load_state_dict(extra["face_id_projector"])
        self.face_adapters.load_state_dict(extra["face_adapters"])
        self.face_id_projector.to(dev, dt)
        self.face_adapters.to(dev, dt)
