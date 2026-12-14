# -*- coding: utf-8 -*-
"""独立模块化跨模态哈希训练目标：HyPProxy、Masked-HBAP、GradedRank、高熵去相关、IP-PRD、TM-FDA 与 Theorem-1 空文本先验。"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def ste_binarize(z: torch.Tensor, ste_w: float) -> torch.Tensor:
    """直通估计器混合离散编码：前向混入 {-1,+1}，反向梯度完整穿透至连续 tanh。"""
    if float(ste_w) <= 0.0:
        return z
    b = z.sign()
    b = torch.where(b == 0, torch.ones_like(b), b)
    z_ste = z + (b - z).detach()
    return (1.0 - float(ste_w)) * z + float(ste_w) * z_ste


class HyPProxyLoss(nn.Module):
    """超球语义代理锚定损失（含单/跨模态不相关样本排斥）。"""

    def __init__(self, num_classes: int = 24, bits: int = 16, alpha: float = 0.8, threshold: float = 0.0, include_single: bool = False):
        super().__init__()
        self.alpha = float(alpha)
        self.threshold = float(threshold)
        self.include_single = bool(include_single)
        self.proxies = nn.Parameter(torch.randn(num_classes, bits))
        nn.init.kaiming_normal_(self.proxies, mode="fan_out")

    def _proxy_and_neg(self, zn: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pn = F.normalize(self.proxies, p=2, dim=1)
        p_num = (y == 1).sum().clamp_min(1)
        n_num = (y == 0).sum().clamp_min(1)
        cos = zn @ pn.T
        pos = torch.where(y == 1, 1.0 - cos, torch.zeros_like(cos)).sum() / p_num
        neg = torch.where(y == 0, F.relu(cos - self.threshold), torch.zeros_like(cos)).sum() / n_num
        return pos + neg

    def _sample_idx(self, y: torch.Tensor) -> torch.Tensor:
        s = y.sum(dim=1)
        return (s >= 1) if self.include_single else (s > 1)

    def forward(self, z_I: torch.Tensor, z_T: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        zIn = F.normalize(z_I.float(), p=2, dim=1)
        zTn = F.normalize(z_T.float(), p=2, dim=1)
        yf = y.float()
        loss = self._proxy_and_neg(zIn, yf) + self._proxy_and_neg(zTn, yf)
        if self.alpha > 0.0:
            idx = self._sample_idx(yf)
            if idx.any():
                yi = yf[idx]
                neg = (yi @ yi.T) == 0
                if neg.any():
                    xi, xt = zIn[idx], zTn[idx]
                    loss = loss + (self.alpha * F.relu((xi @ xi.T) - self.threshold))[neg].mean()
                    loss = loss + (self.alpha * F.relu((xt @ xt.T) - self.threshold))[neg].mean()
                    loss = loss + (self.alpha * F.relu((xi @ xt.T) - self.threshold))[neg].mean()
        return loss


def compute_single_hyp_loss(hyp_fn: HyPProxyLoss, z_mod: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """单分支/特权共识空间的超球代理监督。"""
    if z_mod.shape[0] < 2:
        return z_mod.new_zeros(())
    zn = F.normalize(z_mod.float(), p=2, dim=1)
    yf = y.float()
    loss = hyp_fn._proxy_and_neg(zn, yf)
    if hyp_fn.alpha > 0.0:
        idx = hyp_fn._sample_idx(yf)
        if idx.any():
            yi = yf[idx]
            neg_m = (yi @ yi.T) == 0
            if neg_m.any():
                xi = zn[idx]
                loss = loss + (hyp_fn.alpha * F.relu((xi @ xi.T) - hyp_fn.threshold))[neg_m].mean()
    return loss


def welch_exceeds_margin(num_classes: int, bits: int, base_margin: float = 0.15) -> bool:
    """判断类别超球面 Welch 几何下界是否超过默认间隔（如 MS-COCO 80 类 16-bit）。"""
    c = max(2, int(num_classes))
    k = max(1, int(bits))
    welch = math.sqrt(max(0.0, float(c - k) / float(k * (c - 1))))
    return welch > float(base_margin)


def compute_welch_margin(num_classes: int, bits: int, base_margin: float = 0.15) -> float:
    """仅当超球面 Welch 下界突破 base_margin 时自适应放大间隔，其余情况严格保底 0.15。"""
    c = max(2, int(num_classes))
    k = max(1, int(bits))
    welch = math.sqrt(max(0.0, float(c - k) / float(k * (c - 1))))
    if welch <= float(base_margin):
        return float(base_margin)
    return max(float(base_margin), 1.15 * welch)


def proxy_separation_loss(
    hyp_fn: HyPProxyLoss,
    sep_w: float = 0.10,
    margin_cos: float = 0.15,
    cooccur_mat: torch.Tensor | None = None,
) -> torch.Tensor:
    """保持不同类别代理向量在超球面上具备足够余弦间隔，支持训练集共现豁免。"""
    if float(sep_w) <= 0.0:
        return hyp_fn.proxies.new_zeros(())
    pn = F.normalize(hyp_fn.proxies.float(), p=2, dim=1)
    c_num = pn.shape[0]
    off = 1.0 - torch.eye(c_num, device=pn.device, dtype=pn.dtype)
    if cooccur_mat is not None:
        off = off * (1.0 - cooccur_mat.to(device=pn.device, dtype=pn.dtype).clamp(0.0, 1.0))
    cos = pn @ pn.T
    return float(sep_w) * (F.relu(cos - float(margin_cos)) * off).pow(2).mean()


def high_entropy_bit_loss(
    z_I: torch.Tensor,
    z_T: torch.Tensor,
    bal_w: float = 0.08,
    dec_w: float = 0.04,
    var_target: float = 0.85,
    queue: "MaskedOnlineHashQueue | None" = None,
    queue_cov_k: int = 0,
) -> torch.Tensor:
    """高熵比特均衡与零梯度稀释满秩协方差去相关正则，抑制低比特与高比特汉明碰撞坍缩。"""
    bs, k = z_I.shape
    bal = z_I.mean(dim=0).pow(2).mean() + z_T.mean(dim=0).pow(2).mean()
    use_q_cov = (k >= bs) and (queue is not None) and (queue.filled > 0) and (int(queue_cov_k) > 0)
    if use_q_cov:
        kn = min(int(queue.filled), int(queue_cov_k))
        zI_cov = torch.cat([z_I, queue.q_I[:kn].to(z_I.dtype).detach()], dim=0)
        zT_cov = torch.cat([z_T, queue.q_T[:kn].to(z_T.dtype).detach()], dim=0)
    else:
        zI_cov, zT_cov = z_I, z_T

    n_cov = int(zI_cov.shape[0])
    eye = torch.eye(k, device=z_I.device, dtype=z_I.dtype)
    off = 1.0 - eye
    zc_I = zI_cov - zI_cov.mean(dim=0, keepdim=True)
    zc_T = zT_cov - zT_cov.mean(dim=0, keepdim=True)
    cov_I_raw = (zc_I.T @ zc_I) / float(max(1, n_cov))
    cov_T_raw = (zc_T.T @ zc_T) / float(max(1, n_cov))

    if use_q_cov and n_cov > bs:
        g_scale = float(n_cov) / float(max(1, bs))
        cov_I = cov_I_raw.detach() + g_scale * (cov_I_raw - cov_I_raw.detach())
        cov_T = cov_T_raw.detach() + g_scale * (cov_T_raw - cov_T_raw.detach())
    else:
        cov_I, cov_T = cov_I_raw, cov_T_raw

    dec = (cov_I * off).pow(2).mean() + (cov_T * off).pow(2).mean()
    var_floor = (
        F.relu(float(var_target) - cov_I.diag()).pow(2).mean()
        + F.relu(float(var_target) - cov_T.diag()).pow(2).mean()
    )
    return float(bal_w) * (bal + 0.5 * var_floor) + float(dec_w) * dec


class MaskedOnlineHashQueue(nn.Module):
    """安全在线队列：扩大跨批软汉明 AP 负/正样本对比视野，支持模态文本有效性掩码。"""

    def __init__(self, size: int = 384, bits: int = 16, num_classes: int = 24):
        super().__init__()
        self.size = int(size)
        self.bits = int(bits)
        self.num_classes = int(num_classes)
        self.register_buffer("q_I", torch.zeros(self.size, self.bits))
        self.register_buffer("q_T", torch.zeros(self.size, self.bits))
        self.register_buffer("q_Y", torch.zeros(self.size, self.num_classes))
        self.register_buffer("q_has_t", torch.zeros(self.size, dtype=torch.bool))
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(self, z_I: torch.Tensor, z_T: torch.Tensor, y: torch.Tensor, has_t: torch.Tensor):
        b = int(z_I.shape[0])
        if b <= 0 or self.size <= 0:
            return
        z_I, z_T, y, ht = z_I.detach().float(), z_T.detach().float(), y.detach().float(), has_t.detach().bool()
        if b >= self.size:
            self.q_I.copy_(z_I[-self.size :])
            self.q_T.copy_(z_T[-self.size :])
            self.q_Y.copy_(y[-self.size :])
            self.q_has_t.copy_(ht[-self.size :])
            self.ptr, self.filled = 0, self.size
            return
        end = self.ptr + b
        if end <= self.size:
            self.q_I[self.ptr : end].copy_(z_I)
            self.q_T[self.ptr : end].copy_(z_T)
            self.q_Y[self.ptr : end].copy_(y)
            self.q_has_t[self.ptr : end].copy_(ht)
        else:
            f = self.size - self.ptr
            self.q_I[self.ptr :].copy_(z_I[:f])
            self.q_T[self.ptr :].copy_(z_T[:f])
            self.q_Y[self.ptr :].copy_(y[:f])
            self.q_has_t[self.ptr :].copy_(ht[:f])
            r = b - f
            self.q_I[:r].copy_(z_I[f:])
            self.q_T[:r].copy_(z_T[f:])
            self.q_Y[:r].copy_(y[f:])
            self.q_has_t[:r].copy_(ht[f:])
        self.ptr = end % self.size
        self.filled = min(self.size, self.filled + b)


def _soft_ap_rect(sim: torch.Tensor, pos_m: torch.Tensor, temperature: float = 0.05) -> torch.Tensor:
    _, m_n = sim.shape
    if m_n < 2:
        return sim.new_zeros(())
    diff = sim.unsqueeze(1) - sim.unsqueeze(2)
    non_self = 1.0 - torch.eye(m_n, device=sim.device, dtype=sim.dtype)
    prec = torch.sigmoid(diff / float(temperature)) * non_self.unsqueeze(0)
    soft_rank = 1.0 + prec.sum(dim=2)
    soft_pos_rank = 1.0 + (prec * pos_m.float().unsqueeze(1)).sum(dim=2)
    pos_cnt = pos_m.float().sum(dim=1)
    valid = pos_cnt > 0
    if not valid.any():
        return sim.new_zeros(())
    ap = ((soft_pos_rank / soft_rank.clamp_min(1e-8)) * pos_m.float()).sum(dim=1) / pos_cnt.clamp_min(1.0)
    return 1.0 - ap[valid].mean()


def compute_sym_hbap_loss(
    z_I: torch.Tensor,
    z_T: torch.Tensor,
    y: torch.Tensor,
    queue: MaskedOnlineHashQueue | None,
    q_ramp: float,
    txt_valid: torch.Tensor,
    bits: int = 16,
    temperature: float = 0.05,
    w_i2t: float = 0.38,
    w_t2i: float = 0.56,
    w_i2i: float = 0.03,
    w_t2t: float = 0.03,
) -> torch.Tensor:
    """全对称软汉明 AP 损失（严格对齐二值 mAP@ALL 指标，支持队列扩展）。"""
    b_scale = float(bits)
    y_f = y.float()
    tv = txt_valid.bool()
    n_tv = int(tv.sum())

    l_in = float(w_i2i) * _soft_ap_rect((z_I @ z_I.T) / b_scale, (y_f @ y_f.T) > 0, temperature)
    if n_tv >= 2:
        z_Tv, y_Tv = z_T[tv], y_f[tv]
        l_in = l_in + float(w_i2t) * _soft_ap_rect((z_I @ z_Tv.T) / b_scale, (y_f @ y_Tv.T) > 0, temperature)
        l_in = l_in + float(w_t2i) * _soft_ap_rect((z_Tv @ z_I.T) / b_scale, (y_Tv @ y_f.T) > 0, temperature)
        if float(w_t2t) > 0.0:
            l_in = l_in + float(w_t2t) * _soft_ap_rect((z_Tv @ z_Tv.T) / b_scale, (y_Tv @ y_Tv.T) > 0, temperature)

    if queue is None or queue.filled <= 0 or float(q_ramp) <= 0.0:
        return l_in

    qn = int(queue.filled)
    qI = queue.q_I[:qn].to(z_I.dtype)
    qT = queue.q_T[:qn].to(z_T.dtype)
    qY = queue.q_Y[:qn].to(y_f.dtype)
    qht = queue.q_has_t[:qn].bool()

    G_I = torch.cat([z_I, qI], dim=0)
    G_YI = torch.cat([y_f, qY], dim=0)
    l_q = float(w_i2i) * _soft_ap_rect((z_I @ G_I.T) / b_scale, (y_f @ G_YI.T) > 0, temperature)

    t_parts = ([z_T[tv]] if n_tv > 0 else []) + ([qT[qht]] if bool(qht.any()) else [])
    y_parts = ([y_f[tv]] if n_tv > 0 else []) + ([qY[qht]] if bool(qht.any()) else [])
    if t_parts:
        G_T = torch.cat(t_parts, dim=0)
        G_YT = torch.cat(y_parts, dim=0)
        if G_T.shape[0] >= 2:
            l_q = l_q + float(w_i2t) * _soft_ap_rect((z_I @ G_T.T) / b_scale, (y_f @ G_YT.T) > 0, temperature)
            if n_tv >= 2 and float(w_t2t) > 0.0:
                l_q = l_q + float(w_t2t) * _soft_ap_rect((z_T[tv] @ G_T.T) / b_scale, (y_f[tv] @ G_YT.T) > 0, temperature)
    if n_tv >= 2:
        l_q = l_q + float(w_t2i) * _soft_ap_rect((z_T[tv] @ G_I.T) / b_scale, (y_f[tv] @ G_YI.T) > 0, temperature)

    mix = 0.5 * float(q_ramp)
    return (1.0 - mix) * l_in + mix * l_q


def graded_jaccard_rank_loss(z_I: torch.Tensor, z_T: torch.Tensor, y: torch.Tensor, bits: int = 16, num_pairs: int = 128) -> torch.Tensor:
    """基于精确多标签 Jaccard 重叠度的分级序保持软汉明排序约束。"""
    b = int(z_I.shape[0])
    if b < 8:
        return z_I.new_zeros(())
    yf = y.float()
    inter = yf @ yf.T
    s = yf.sum(dim=1, keepdim=True)
    jmat = inter / (s + s.T - inter).clamp_min(1e-6)

    sim_it = (z_I @ z_T.T) / float(bits)
    sim_ti = sim_it.T
    p1 = torch.randint(0, b, (b, int(num_pairs)), device=z_I.device)
    p2 = torch.randint(0, b, (b, int(num_pairs)), device=z_I.device)
    rows = torch.arange(b, device=z_I.device)[:, None]
    j1, j2 = jmat[rows, p1], jmat[rows, p2]
    mask = (j1 > j2 + 0.20) & (j1 > 0.30)
    if not mask.any():
        return z_I.new_zeros(())
    margin = 0.25 * (j1 - j2)
    l1 = F.relu(margin - (sim_it[rows, p1] - sim_it[rows, p2]))[mask].mean()
    l2 = F.relu(margin - (sim_ti[rows, p1] - sim_ti[rows, p2]))[mask].mean()
    return 0.5 * (l1 + l2)


def compute_priv_crd64_loss(
    z_If: torch.Tensor,
    z_Tf: torch.Tensor,
    z_priv64: torch.Tensor,
    bits: int = 16,
    tau_t: float = 0.12,
    tau_s: float = 0.08,
    w_t2i: float = 0.70,
    w_i2t: float = 0.30,
    txt_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """特权 64-bit 共识关系蒸馏 CRD-64（支持 Stage-1/Stage-2，仅作用于连续平滑码 z_If / z_Tf）。"""
    b_sz = int(z_If.shape[0])
    if b_sz < 2:
        return z_If.new_zeros(())
    zc = F.normalize(z_priv64.float().detach(), dim=-1)
    eye = torch.eye(b_sz, device=z_If.device, dtype=torch.bool)
    p_t = F.softmax(((zc @ zc.T) / float(tau_t)).masked_fill(eye, -1e4), dim=-1)
    scale = float(bits) * float(tau_s)
    s_t2i = ((z_Tf.float() @ z_If.float().detach().T) / scale).masked_fill(eye, -1e4)
    s_i2t = ((z_If.float() @ z_Tf.float().detach().T) / scale).masked_fill(eye, -1e4)
    l_i2t = F.kl_div(F.log_softmax(s_i2t, dim=-1), p_t, reduction="batchmean")
    if txt_valid is None:
        l_t2i = F.kl_div(F.log_softmax(s_t2i, dim=-1), p_t, reduction="batchmean")
    else:
        tv = txt_valid.bool()
        if int(tv.sum()) >= 2:
            kl_rows = F.kl_div(F.log_softmax(s_t2i, dim=-1), p_t, reduction="none").sum(dim=-1)
            l_t2i = kl_rows[tv].mean()
        else:
            l_t2i = z_If.new_zeros(())
    return float(w_t2i) * l_t2i + float(w_i2t) * l_i2t


def compute_tm_fda_loss(
    f_t: torch.Tensor,
    f_t0: torch.Tensor,
    E0: torch.Tensor,
    txt_valid: torch.Tensor,
    tau_c: float = 0.07,
    tau_nn: float = 0.10,
) -> torch.Tensor:
    """文本流形双层分布保持损失（TM-FDA）：冻结 CLIP 零样本语义锚点 KL + 批内局部邻域拓扑 KL。"""
    tv = txt_valid.bool()
    n_v = int(tv.sum())
    if n_v < 4:
        return f_t.new_zeros(())
    ft_n = F.normalize(f_t[tv].float(), dim=-1)
    ft0_n = F.normalize(f_t0[tv].float().detach(), dim=-1)
    e0_n = E0.float().detach()

    p0_c = F.softmax((ft0_n @ e0_n.T) / float(tau_c), dim=-1)
    log_q_c = F.log_softmax((ft_n @ e0_n.T) / float(tau_c), dim=-1)
    l_anc = float(tau_c) * F.kl_div(log_q_c, p0_c, reduction="batchmean")

    eye = torch.eye(n_v, device=f_t.device, dtype=torch.bool)
    p0_nn = F.softmax(((ft0_n @ ft0_n.T) / float(tau_nn)).masked_fill(eye, -1e4), dim=-1)
    log_q_nn = F.log_softmax(((ft_n @ ft_n.T) / float(tau_nn)).masked_fill(eye, -1e4), dim=-1)
    l_nn = float(tau_nn) * F.kl_div(log_q_nn, p0_nn, reduction="batchmean")
    return l_anc + l_nn


def compute_priv_proj_loss(
    z_Imix: torch.Tensor,
    z_Tmix: torch.Tensor,
    z_priv: torch.Tensor,
    proj_priv: nn.Module,
    txt_valid: torch.Tensor,
) -> torch.Tensor:
    """Stiefel 行正交主子空间正向投影对齐损失（杜绝逆向重构连续幅值走私）。"""
    k_aux = int(z_priv.shape[1])
    k_tgt = int(z_Imix.shape[1])
    scale = math.sqrt(float(k_aux) / float(max(1, k_tgt)))
    z_proj = torch.tanh(scale * proj_priv(z_priv.detach().float()))
    zp_n = F.normalize(z_proj, p=2, dim=-1)
    zi_n = F.normalize(z_Imix.float(), p=2, dim=-1)
    loss = (1.0 - (zi_n * zp_n).sum(dim=-1)).mean()
    tv = txt_valid.bool()
    if int(tv.sum()) >= 1:
        zt_n = F.normalize(z_Tmix[tv].float(), p=2, dim=-1)
        loss = loss + (1.0 - (zt_n * zp_n[tv]).sum(dim=-1)).mean()
    return loss


def _pearson_row_dist(s_stu: torch.Tensor, s_tea: torch.Tensor) -> torch.Tensor:
    su = s_stu - s_stu.mean(dim=-1, keepdim=True)
    tu = s_tea - s_tea.mean(dim=-1, keepdim=True)
    su_n = su / su.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    tu_n = tu / tu.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return (1.0 - (su_n * tu_n).sum(dim=-1)).mean()


def compute_corr_crd_loss(
    z_Imix: torch.Tensor,
    z_Tmix: torch.Tensor,
    z_priv: torch.Tensor,
    txt_valid: torch.Tensor,
    bits: int = 16,
    w_t2i: float = 0.70,
    w_i2t: float = 0.30,
) -> torch.Tensor:
    """仿射不变双方向 Pearson 相关蒸馏（Corr-CRD，消除跨比特球面方差与温度失配）。"""
    b_sz = int(z_Imix.shape[0])
    tv = txt_valid.bool()
    n_tv = int(tv.sum())
    if b_sz < 4 or n_tv < 4:
        return z_Imix.new_zeros(())
    zp_n = F.normalize(z_priv.detach().float(), dim=-1)
    s_priv = zp_n @ zp_n.T
    b_scale = float(bits)

    idx_ne = tv.nonzero(as_tuple=True)[0]
    s_t2i_full = (z_Tmix[idx_ne].float() @ z_Imix.float().detach().T) / b_scale
    s_p_t2i = s_priv[idx_ne]
    cols = torch.arange(b_sz, device=z_Imix.device).unsqueeze(0)
    keep_t2i = cols != idx_ne.unsqueeze(1)
    l_t2i = _pearson_row_dist(
        s_t2i_full[keep_t2i].view(n_tv, b_sz - 1),
        s_p_t2i[keep_t2i].view(n_tv, b_sz - 1),
    )

    s_i2t_sub = (z_Imix.float() @ z_Tmix[idx_ne].float().detach().T) / b_scale
    s_p_i2t = s_priv[:, idx_ne]
    rows = torch.arange(b_sz, device=z_Imix.device).unsqueeze(1)
    keep_i2t = rows != idx_ne.unsqueeze(0)
    l_i2t_parts = []
    if n_tv >= 4:
        m_ne = keep_i2t[tv]
        l_i2t_parts.append(
            _pearson_row_dist(
                s_i2t_sub[tv][m_ne].view(n_tv, n_tv - 1),
                s_p_i2t[tv][m_ne].view(n_tv, n_tv - 1),
            ) * float(n_tv)
        )
    n_emp = b_sz - n_tv
    if n_emp >= 1:
        l_i2t_parts.append(_pearson_row_dist(s_i2t_sub[~tv], s_p_i2t[~tv]) * float(n_emp))
    l_i2t = sum(l_i2t_parts) / float(b_sz)
    return float(w_t2i) * l_t2i + float(w_i2t) * l_i2t


def compute_emp_bayes_loss(
    z_emp: torch.Tensor,
    z_V_all: torch.Tensor,
    y_all: torch.Tensor,
    emp_prior_or_mat: torch.Tensor,
    bits: int = 16,
    tau: float = 0.08,
) -> torch.Tensor:
    """仅训练集空文本先验期望相关性排序对齐（2D 矩阵用 Theorem 1 精确联合命中率，1D 向后兼容）。"""
    m = int(z_V_all.shape[0])
    if m < 4 or emp_prior_or_mat.numel() == 0:
        return z_emp.new_zeros(())
    l_jc = y_all.float().clamp(0.0, 1.0)
    if emp_prior_or_mat.ndim == 2:
        w_j = ((emp_prior_or_mat.float() @ l_jc.T) > 0).float().mean(dim=0)
    else:
        p_c = emp_prior_or_mat.view(1, -1).clamp(0.0, 0.999)
        w_j = 1.0 - torch.prod(1.0 - p_c * l_jc, dim=-1)
    s_j = (z_emp.float() @ z_V_all.detach().float().T).squeeze(0) / float(bits)
    dw = (w_j.unsqueeze(1) - w_j.unsqueeze(0)).clamp_min(0.0)
    denom = dw.sum()
    if float(denom) < 1e-6:
        return z_emp.new_zeros(())
    diff = (s_j.unsqueeze(0) - s_j.unsqueeze(1)) / float(tau)
    return (dw * F.softplus(diff)).sum() / denom


def compute_priv_grf_teacher_loss(
    hyp_fn: HyPProxyLoss,
    z_priv: torch.Tensor,
    z_priv_mix: torch.Tensor,
    y: torch.Tensor,
    bits: int = 16,
    temperature: float = 0.05,
) -> torch.Tensor:
    """复用冻结主 HyP 代理与软汉明排序的同维特权共识教师损失（零主代理/主干梯度冲突）。"""
    if int(z_priv.shape[0]) < 2:
        return z_priv.new_zeros(())
    pn = F.normalize(hyp_fn.proxies.detach().float(), p=2, dim=1)
    zn = F.normalize(z_priv.float(), p=2, dim=1)
    yf = y.float()
    p_num = (yf == 1).sum().clamp_min(1)
    n_num = (yf == 0).sum().clamp_min(1)
    cos_p = zn @ pn.T
    pos = torch.where(yf == 1, 1.0 - cos_p, torch.zeros_like(cos_p)).sum() / p_num
    neg = torch.where(yf == 0, F.relu(cos_p - hyp_fn.threshold), torch.zeros_like(cos_p)).sum() / n_num
    loss = pos + neg
    if hyp_fn.alpha > 0.0:
        idx = hyp_fn._sample_idx(yf)
        if idx.any():
            yi = yf[idx]
            neg_m = (yi @ yi.T) == 0
            if neg_m.any():
                xp = zn[idx]
                loss = loss + (hyp_fn.alpha * F.relu((xp @ xp.T) - hyp_fn.threshold))[neg_m].mean()
    zm = z_priv_mix.float()
    loss = loss + 2.0 * _soft_ap_rect((zm @ zm.T) / float(bits), (yf @ yf.T) > 0, temperature=temperature)
    return loss + 0.05 * z_priv.float().mean(dim=0).pow(2).mean()


def compute_priv_grf_distill_loss(
    z_Imix: torch.Tensor,
    z_Tmix: torch.Tensor,
    z_priv: torch.Tensor,
    txt_valid: torch.Tensor,
    bits: int = 16,
    w_t2i: float = 0.65,
    w_i2t: float = 0.35,
) -> torch.Tensor:
    """同维 K-bit 特权共识方向 + 仿射不变关系结构蒸馏（仅作用于有效图文样本，倾斜补强弱模态）。"""
    tv = txt_valid.bool()
    if int(z_Imix.shape[0]) < 4 or int(tv.sum()) < 4:
        return z_Imix.new_zeros(())
    zp = z_priv.detach().float()
    zp_n = F.normalize(zp, p=2, dim=-1)
    zi_n = F.normalize(z_Imix.float(), p=2, dim=-1)
    zt_n = F.normalize(z_Tmix.float(), p=2, dim=-1)
    l_bit = float(w_i2t) * (1.0 - (zi_n[tv] * zp_n[tv]).sum(dim=-1)).mean() + float(w_t2i) * (
        1.0 - (zt_n[tv] * zp_n[tv]).sum(dim=-1)
    ).mean()
    l_rel = compute_corr_crd_loss(z_Imix, z_Tmix, zp, txt_valid, bits=bits, w_t2i=w_t2i, w_i2t=w_i2t)
    return 0.5 * l_bit + 0.5 * l_rel


def compute_soft_ap_self_loss(
    z: torch.Tensor,
    y: torch.Tensor,
    bits: int = 64,
    temperature: float = 0.05,
) -> torch.Tensor:
    """高维特权共识教师批内软汉明 AP 排序自监督，锐化跨样本排序相似度结构。"""
    if int(z.shape[0]) < 2:
        return z.new_zeros(())
    zf = z.float()
    yf = y.float()
    return _soft_ap_rect((zf @ zf.T) / float(bits), (yf @ yf.T) > 0, temperature=temperature)
