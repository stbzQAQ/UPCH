# -*- coding: utf-8 -*-
"""严格单模态跨模态哈希网络（支持 M0 基座 / M1 概念聚合 / M2 64-bit 特权共识教师开关）。"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from clip_lib.model import build_model
from ops.runtime_guard import interpolate_clip_pos_embed

AUX_MODULE_NAMES = (
    "vis_aux_64",
    "txt_aux_64",
    "priv_consensus_gate",
    "proj_priv",
    "bit_decoder_v",
    "bit_decoder_t",
    "aux_cls_vis",
    "priv_grf",
)


class ResidualHashHead(nn.Module):
    """线性跳连 + 轻量化非线性残差哈希投影头。"""

    def __init__(self, dim: int = 512, hidden: int = 256, bits: int = 16, dropout: float = 0.05):
        super().__init__()
        self.lin_skip = nn.Linear(dim, bits)
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, bits),
        )
        self.drop_out = nn.Dropout(p=float(dropout))

    def forward(self, f: torch.Tensor, beta: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        u = self.lin_skip(f) + 0.25 * self.mlp(f)
        z = torch.tanh(float(beta) * self.drop_out(u))
        return u, z

    def forward_detached_weights(self, f: torch.Tensor, beta: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        """仅让梯度穿透至输入特征 f，锁定哈希头自身权重（无 Dropout 以保证确定性）。"""
        ln, fc1, fc2 = self.mlp[0], self.mlp[1], self.mlp[4]
        u_skip = F.linear(f, self.lin_skip.weight.detach(), self.lin_skip.bias.detach())
        h = F.layer_norm(
            f,
            ln.normalized_shape,
            ln.weight.detach() if ln.weight is not None else None,
            ln.bias.detach() if ln.bias is not None else None,
            ln.eps,
        )
        h = F.gelu(F.linear(h, fc1.weight.detach(), fc1.bias.detach()))
        u_mlp = F.linear(h, fc2.weight.detach(), fc2.bias.detach())
        u = u_skip + 0.25 * u_mlp
        z = torch.tanh(float(beta) * u)
        return u, z


class UniConceptPool(nn.Module):
    """M1：零初始化严格单模态局部概念原型聚合层（alpha_init=0.0 保障 0-Epoch 零无损）。"""

    def __init__(self, dim: int = 512, num_concepts: int = 8, alpha_init: float = 0.0, alpha_max: float = 0.25):
        super().__init__()
        self.dim = int(dim)
        self.num_concepts = int(num_concepts)
        self.alpha_max = float(alpha_max)
        self.concepts = nn.Parameter(torch.randn(self.num_concepts, self.dim) * 0.02)
        self.ln = nn.LayerNorm(self.dim)
        self.proj = nn.Linear(self.dim, self.dim)
        self.out_ln = nn.LayerNorm(self.dim)
        ratio = max(0.0, min(0.99, float(alpha_init) / max(1e-4, self.alpha_max)))
        self.alpha_logit = nn.Parameter(torch.tensor(math.atanh(ratio), dtype=torch.float32))

    def gate_value(self) -> torch.Tensor:
        return self.alpha_max * torch.tanh(self.alpha_logit)

    def forward(
        self,
        f_global: torch.Tensor,
        tokens: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tok_f = tokens.float()
        k = F.normalize(self.ln(tok_f), dim=-1)
        q = F.normalize(self.concepts.float(), dim=-1)
        logits = torch.einsum("bld,kd->bkl", k, q) * (1.0 / 0.12)
        if valid_mask is not None:
            has_tok = valid_mask.any(dim=1)
            m = valid_mask.unsqueeze(1).expand_as(logits)
            safe_logits = logits.masked_fill(~m, -1e4)
            w = torch.softmax(safe_logits, dim=-1) * m.float()
            w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            pooled = torch.einsum("bkl,bld->bkd", w, tok_f).mean(dim=1)
            pooled = torch.where(has_tok.unsqueeze(1), pooled, torch.zeros_like(pooled))
        else:
            w = torch.softmax(logits, dim=-1)
            pooled = torch.einsum("bkl,bld->bkd", w, tok_f).mean(dim=1)

        fg = f_global.float()
        p_proj = self.proj(self.out_ln(pooled))
        out = F.normalize(p_proj, dim=-1) * fg.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        if valid_mask is not None:
            out = torch.where(valid_mask.any(dim=1).unsqueeze(1), out, torch.zeros_like(out))
        return fg + self.gate_value() * out


class PrivConsensusGate64(nn.Module):
    """M2：仅训练期掩码感知高维特权跨模态门控共识教师（测试/推理期完全卸载）。"""

    def __init__(self, aux_bits: int = 64, hidden: int = 128, dropout: float = 0.15):
        super().__init__()
        self.aux_bits = int(aux_bits)
        ctx_dim = self.aux_bits * 4
        self.alpha_net = nn.Sequential(
            nn.LayerNorm(ctx_dim),
            nn.Linear(ctx_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.aux_bits),
        )
        nn.init.constant_(self.alpha_net[-1].bias, 0.6)
        self.gate_net = nn.Sequential(
            nn.LayerNorm(ctx_dim),
            nn.Linear(ctx_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.aux_bits),
        )
        self.delta_net = nn.Sequential(
            nn.LayerNorm(ctx_dim),
            nn.Linear(ctx_dim, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, self.aux_bits),
        )

    def forward(
        self,
        za_v: torch.Tensor,
        za_t: torch.Tensor,
        txt_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        zv = za_v.detach().float()
        zt = za_t.detach().float()
        ctx = torch.cat([zv, zt, zv * zt, (zv - zt).abs()], dim=-1)
        alpha = torch.sigmoid(self.alpha_net(ctx))
        g = torch.sigmoid(self.gate_net(ctx))
        d = self.delta_net(ctx)
        fused = torch.tanh(alpha * zv + (1.0 - alpha) * zt + 0.35 * g * d)
        if txt_valid is not None:
            m = txt_valid.bool().unsqueeze(1)
            return torch.where(m, fused, zv)
        return fused


class PrivGRFTeacher(nn.Module):
    """同维 512d→K-bit 仅训练期特权门控残差融合教师（对主干特征 detach 隔离冲突梯度，推理期卸载）。"""

    def __init__(self, dim: int = 512, hidden: int = 256, bits: int = 16, dropout: float = 0.10):
        super().__init__()
        self.dim = int(dim)
        self.bits = int(bits)
        ctx_dim = self.dim * 4
        self.alpha_net = nn.Sequential(
            nn.LayerNorm(ctx_dim),
            nn.Linear(ctx_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.dim),
        )
        nn.init.constant_(self.alpha_net[-1].bias, 0.6)
        self.delta_net = nn.Sequential(
            nn.LayerNorm(ctx_dim),
            nn.Linear(ctx_dim, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, self.dim),
        )
        nn.init.normal_(self.delta_net[-1].weight, std=1e-3)
        nn.init.zeros_(self.delta_net[-1].bias)
        self.hash_head = ResidualHashHead(self.dim, hidden, self.bits, dropout=float(dropout))

    def forward(
        self,
        f_v: torch.Tensor,
        f_t: torch.Tensor,
        txt_valid: torch.Tensor | None = None,
        beta: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fv = F.normalize(f_v.detach().float(), dim=-1)
        ft = F.normalize(f_t.detach().float(), dim=-1)
        ctx = torch.cat([fv, ft, fv * ft, (fv - ft).abs()], dim=-1)
        alpha = torch.sigmoid(self.alpha_net(ctx))
        f_fused = F.normalize(alpha * fv + (1.0 - alpha) * ft + 0.35 * self.delta_net(ctx), dim=-1)
        if txt_valid is not None:
            f_priv = torch.where(txt_valid.bool().unsqueeze(1), f_fused, fv)
        else:
            f_priv = f_fused
        return self.hash_head(f_priv, beta=beta)


class CMHPaper2Model(nn.Module):
    """严格单模态双编码器主干（绝不引入文本辅助分类头 aux_cls_txt）。"""

    def __init__(
        self,
        clip_state_dict: dict,
        num_classes: int = 24,
        bits: int = 16,
        img_res: int = 448,
        use_m1: bool = False,
        use_m2: bool = False,
        num_concepts: int = 8,
        alpha_init: float = 0.0,
        alpha_max: float = 0.25,
        vis_head_dropout: float = 0.05,
        txt_head_dropout: float = 0.05,
        aux_bits: int = 64,
        use_ip_prd: bool = False,
        use_priv_grf: bool = False,
        use_aux_vis: bool = True,
        freeze_txt_embed: bool = False,
        freeze_txt_layers: int = 0,
        use_empty_bypass: bool = True,
        use_ortho_proj: bool = True,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.bits = int(bits)
        self.img_res = int(img_res)
        self.use_m1 = bool(use_m1)
        self.use_m2 = bool(use_m2)
        self.aux_bits = int(aux_bits)
        self.use_ip_prd = bool(use_ip_prd)
        self.use_priv_grf = bool(use_priv_grf)
        self.use_aux_vis = bool(use_aux_vis)
        self.freeze_txt_embed = bool(freeze_txt_embed)
        self.freeze_txt_layers = int(freeze_txt_layers)
        self.use_empty_bypass = bool(use_empty_bypass)
        self.use_ortho_proj = bool(use_ortho_proj)

        sd_interp = interpolate_clip_pos_embed(clip_state_dict, self.img_res)
        self.clip = build_model(sd_interp).float()
        self.clip.logit_scale.requires_grad_(False)

        if self.use_m1:
            self.vis_pool = UniConceptPool(512, num_concepts=num_concepts, alpha_init=alpha_init, alpha_max=alpha_max)
            self.txt_pool = UniConceptPool(512, num_concepts=num_concepts, alpha_init=alpha_init, alpha_max=alpha_max)
        else:
            self.vis_pool = None
            self.txt_pool = None

        # 空文本物理零梯度隔离原型（eot_idx <= 1 时旁路 CLIP 文本编码器与 txt_pool）
        self.empty_txt_feat = nn.Parameter(torch.zeros(1, 512))
        nn.init.normal_(self.empty_txt_feat, std=0.02)

        self.vis_hash_head = ResidualHashHead(512, 256, self.bits, dropout=float(vis_head_dropout))
        self.txt_hash_head = ResidualHashHead(512, 256, self.bits, dropout=float(txt_head_dropout))

        # 仅训练期辅助模块（绝不参与 encode_image_hash / encode_text_hash，绝不加文本分类头）
        self.aux_cls_vis = nn.Linear(512, self.num_classes) if self.use_aux_vis else None
        self.priv_grf = PrivGRFTeacher(512, 256, self.bits, dropout=0.10) if self.use_priv_grf else None
        if self.use_m2:
            self.vis_aux_64 = ResidualHashHead(512, 256, self.aux_bits, dropout=float(vis_head_dropout))
            self.txt_aux_64 = ResidualHashHead(512, 256, self.aux_bits, dropout=float(txt_head_dropout))
            self.priv_consensus_gate = PrivConsensusGate64(aux_bits=self.aux_bits, hidden=128, dropout=0.15)
            if self.use_ip_prd:
                lin_priv = nn.Linear(self.aux_bits, self.bits, bias=False)
                self.proj_priv = nn.utils.parametrizations.orthogonal(lin_priv) if self.use_ortho_proj else lin_priv
                self.bit_decoder_v = None
                self.bit_decoder_t = None
            else:
                self.proj_priv = None
                self.bit_decoder_v = nn.Sequential(nn.Linear(self.bits, 128), nn.GELU(), nn.Linear(128, self.aux_bits), nn.Tanh())
                self.bit_decoder_t = nn.Sequential(nn.Linear(self.bits, 128), nn.GELU(), nn.Linear(128, self.aux_bits), nn.Tanh())
        else:
            self.vis_aux_64 = None
            self.txt_aux_64 = None
            self.priv_consensus_gate = None
            self.proj_priv = None
            self.bit_decoder_v = None
            self.bit_decoder_t = None

        if self.freeze_txt_embed:
            self.clip.token_embedding.weight.requires_grad_(False)
            self.clip.positional_embedding.requires_grad_(False)
        if self.freeze_txt_layers > 0:
            n_blk = min(self.freeze_txt_layers, len(self.clip.transformer.resblocks))
            for blk in self.clip.transformer.resblocks[:n_blk]:
                for p in blk.parameters():
                    p.requires_grad_(False)

    def _encode_vis_tokens(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v = self.clip.visual
        dtype = v.conv1.weight.dtype
        x = v.conv1(image.type(dtype))
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls_tok = v.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls_tok, x], dim=1)
        x = x + v.positional_embedding.to(x.dtype)
        x = v.ln_pre(x)
        x = x.permute(1, 0, 2)
        x = v.transformer(x)
        x = x.permute(1, 0, 2)
        x_post = v.ln_post(x)
        if v.proj is not None:
            x_post = x_post @ v.proj
        return x_post[:, 0, :].float(), x_post[:, 1:, :].float()

    def _encode_txt_tokens(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.clip
        dtype = c.dtype
        x = c.token_embedding(tokens).type(dtype)
        x = x + c.positional_embedding[: x.size(1), :].type(dtype)
        x = x.permute(1, 0, 2)
        x = c.transformer(x)
        x = x.permute(1, 0, 2)
        x = c.ln_final(x).type(dtype)
        eot_idx = tokens.argmax(dim=-1)
        all_toks = (x @ c.text_projection).float()
        f_eos = all_toks[torch.arange(tokens.shape[0], device=tokens.device), eot_idx]
        pos = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
        valid_mask = (pos > 0) & (pos < eot_idx.unsqueeze(1)) & (tokens > 0)
        return f_eos, all_toks, valid_mask

    def encode_image_feat(self, image: torch.Tensor) -> torch.Tensor:
        if self.vis_pool is None:
            return self.clip.encode_image(image).float()
        f_cls, p_vis = self._encode_vis_tokens(image)
        return self.vis_pool(f_cls, p_vis, valid_mask=None)

    def encode_text_feat(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim == 3:
            tokens = tokens[:, 0, :]
        if not self.use_empty_bypass:
            if self.txt_pool is None:
                return self.clip.encode_text(tokens).float()
            f_eos, p_txt, vmask = self._encode_txt_tokens(tokens)
            return self.txt_pool(f_eos, p_txt, valid_mask=vmask).float()
        eot_idx = tokens.argmax(dim=-1)
        is_empty = eot_idx <= 1
        ne_idx = (~is_empty).nonzero(as_tuple=True)[0]
        f_out = self.empty_txt_feat.float().expand(tokens.shape[0], -1).clone()
        if ne_idx.numel() > 0:
            if self.txt_pool is None:
                f_out[ne_idx] = self.clip.encode_text(tokens[ne_idx]).float()
            else:
                f_eos, p_txt, vmask = self._encode_txt_tokens(tokens[ne_idx])
                f_out[ne_idx] = self.txt_pool(f_eos, p_txt, valid_mask=vmask).float()
        return f_out

    def encode_image_hash(self, image: torch.Tensor, beta: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, dict]:
        f_v = self.encode_image_feat(image)
        u_v, z_v = self.vis_hash_head(f_v, beta=beta)
        return u_v, z_v, {"f_mod": f_v}

    def encode_text_hash(self, tokens: torch.Tensor, eos: torch.Tensor | None = None, beta: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, dict]:
        f_t = self.encode_text_feat(tokens)
        u_t, z_t = self.txt_hash_head(f_t, beta=beta)
        return u_t, z_t, {"f_mod": f_t}

    def encode_empty_hash(self, beta: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        return self.txt_hash_head(self.empty_txt_feat.float(), beta=beta)

    def encode_empty_hash_isolated(self, beta: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        """空文本孤立哈希编码：梯度仅更新 empty_txt_feat，零干扰 txt_hash_head。"""
        return self.txt_hash_head.forward_detached_weights(self.empty_txt_feat.float(), beta=beta)

    def forward_pair(self, image: torch.Tensor, tokens: torch.Tensor, eos: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        u_v, _, _ = self.encode_image_hash(image, beta=1.0)
        u_t, _, _ = self.encode_text_hash(tokens, eos=eos, beta=1.0)
        return u_v, u_t
