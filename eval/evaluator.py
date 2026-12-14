# -*- coding: utf-8 -*-
"""高精度 GPU 多口径汉明检索评测、三项硬合规探针、确定性 MV4 与 53 同构 .mat 导出。"""
import copy
import time
from pathlib import Path

import numpy as np
import scipy.io as scio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.datasets import CMHDataset, make_4view_ids
from models.cmh_net import AUX_MODULE_NAMES


def code_health(B: np.ndarray) -> dict:
    """统计二值哈希码健康度：比特均值偏置、平均互相关性、唯一码字数与香农信息熵。"""
    Bf = B.astype(np.float64)
    n, bits = Bf.shape
    bit_mean_abs = float(np.abs(Bf.mean(axis=0)).mean())
    centered = Bf - Bf.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(1, n)
    std = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    corr = cov / np.outer(std, std)
    off = corr[~np.eye(bits, dtype=bool)]
    bit_corr_abs = float(np.abs(off).mean()) if off.size > 0 else 0.0

    packed = np.packbits((B > 0).astype(np.uint8), axis=1)
    _, cnts = np.unique(packed, axis=0, return_counts=True)
    probs = cnts.astype(np.float64) / float(n)
    entropy_bits = float(-(probs * np.log2(np.clip(probs, 1e-15, None))).sum())
    return dict(
        bits=int(bits),
        num_samples=int(n),
        unique_codes=int(len(cnts)),
        entropy_bits=round(entropy_bits, 4),
        entropy_ratio=round(entropy_bits / float(bits), 4),
        bit_mean_abs=round(bit_mean_abs, 4),
        bit_corr_abs=round(bit_corr_abs, 4),
    )


@torch.no_grad()
def _exact_tie_gpu(
    q_t: torch.Tensor,
    r_t: torch.Tensor,
    ql_t: torch.Tensor,
    rl_t: torch.Tensor,
    bits: int,
    harm: torch.Tensor,
    chunk: int = 128,
) -> float:
    nq, _ = q_t.shape
    nb = bits + 1
    rl_trans = rl_t.T
    r_trans = r_t.T
    ap_sum = 0.0
    for s in range(0, nq, chunk):
        e = min(nq, s + chunk)
        m = e - s
        rel = (ql_t[s:e] @ rl_trans) > 0
        h = torch.round(0.5 * (float(bits) - (q_t[s:e] @ r_trans))).to(torch.int16).clamp_(0, bits)
        ns = torch.empty((m, nb), dtype=torch.int64, device=q_t.device)
        ps = torch.empty((m, nb), dtype=torch.int64, device=q_t.device)
        for b in range(nb):
            mask = h == b
            ns[:, b] = mask.sum(dim=1, dtype=torch.int64)
            ps[:, b] = (mask & rel).sum(dim=1, dtype=torch.int64)

        cs_n = torch.cumsum(ns, dim=1)
        cs_p = torch.cumsum(ps, dim=1)
        pn = cs_n - ns
        pp = cs_p - ps
        h_diff = harm[cs_n] - harm[pn]
        nsf, psf = ns.double(), ps.double()
        rate = torch.where(ns > 1, (psf - 1.0) / (nsf - 1.0).clamp_min(1.0), torch.zeros_like(nsf))
        term = (psf / nsf.clamp_min(1.0)) * ((pp.double() + 1.0 - rate * (pn.double() + 1.0)) * h_diff + rate * nsf)
        term = torch.where((ns > 0) & (ps > 0), term, torch.zeros_like(term))
        num = term.sum(dim=1)
        tot_p = ps.sum(dim=1).double()
        ap = torch.where(tot_p > 0, num / tot_p.clamp_min(1.0), torch.zeros_like(num))
        ap_sum += float(ap.sum().item())
    return (ap_sum / max(1, nq)) * 100.0


@torch.no_grad()
def _sort_and_5k_gpu(
    q_t: torch.Tensor,
    r_t: torch.Tensor,
    ql_t: torch.Tensor,
    rl_t: torch.Tensor,
    bits: int,
    topk: int = 5000,
    chunk: int = 64,
) -> tuple[float, float]:
    nq, nr = int(q_t.shape[0]), int(r_t.shape[0])
    k = min(int(topk), nr)
    rl_trans = rl_t.T
    r_trans = r_t.T
    ranks_all = torch.arange(1, nr + 1, dtype=torch.float64, device=q_t.device).unsqueeze(0)
    ranks_k = ranks_all[:, :k]
    shift = max(1, int(max(1, nr) - 1).bit_length())
    key_dtype = torch.int32 if (int(bits) <= 256 and shift <= 22) else torch.int64
    col_idx = torch.arange(nr, dtype=key_dtype, device=q_t.device).unsqueeze(0)
    leg_sum, k_sum = 0.0, 0.0
    for s in range(0, nq, chunk):
        e = min(nq, s + chunk)
        rel = (ql_t[s:e] @ rl_trans) > 0
        h_int = torch.round(0.5 * (float(bits) - (q_t[s:e] @ r_trans))).to(key_dtype).clamp_(0, int(bits))
        key = (h_int << shift) | col_idx
        order = torch.argsort(key, dim=1, stable=False)
        ranked = torch.gather(rel, dim=1, index=order)

        cum = ranked.cumsum(dim=1).double()
        tot = rel.sum(dim=1).double()
        ap_all = ((cum / ranks_all) * ranked.double()).sum(dim=1) / tot.clamp_min(1.0)
        leg_sum += float(ap_all.sum().item())

        rel_k = ranked[:, :k].double()
        cum_k = rel_k.cumsum(dim=1)
        pos_k = rel_k.sum(dim=1)
        ap_k = ((cum_k / ranks_k) * rel_k).sum(dim=1) / pos_k.clamp_min(1.0)
        k_sum += float(ap_k.sum().item())
    return (leg_sum / max(1, nq)) * 100.0, (k_sum / max(1, nq)) * 100.0


@torch.no_grad()
def eval_hamming_multi_ruler_gpu(
    qB_I: np.ndarray,
    qB_T: np.ndarray,
    rB_I: np.ndarray,
    rB_T: np.ndarray,
    qL: np.ndarray,
    rL: np.ndarray,
    n_train: int,
    device: torch.device,
    include_sort_rulers: bool = True,
) -> dict:
    """在 GPU 上分块精确计算 exact_all、legacy_sort_all、at5k、seen 与 unseen。"""
    bits = int(qB_I.shape[1])
    nr = int(rB_I.shape[0])
    q_chunk = 128 if nr <= 30000 else 64

    qI = torch.from_numpy(qB_I).to(device=device, dtype=torch.float32)
    qT = torch.from_numpy(qB_T).to(device=device, dtype=torch.float32)
    rI = torch.from_numpy(rB_I).to(device=device, dtype=torch.float32)
    rT = torch.from_numpy(rB_T).to(device=device, dtype=torch.float32)
    ql = torch.from_numpy(qL).to(device=device, dtype=torch.float32)
    rl = torch.from_numpy(rL).to(device=device, dtype=torch.float32)

    harm = torch.zeros(nr + 1, dtype=torch.float64, device=device)
    harm[1:] = torch.cumsum(1.0 / torch.arange(1, nr + 1, dtype=torch.float64, device=device), dim=0)

    ex_i2t = _exact_tie_gpu(qI, rT, ql, rl, bits, harm, chunk=q_chunk)
    ex_t2i = _exact_tie_gpu(qT, rI, ql, rl, bits, harm, chunk=q_chunk)
    sn_i2t = _exact_tie_gpu(qI, rT[:n_train], ql, rl[:n_train], bits, harm, chunk=128)
    sn_t2i = _exact_tie_gpu(qT, rI[:n_train], ql, rl[:n_train], bits, harm, chunk=128)
    un_i2t = _exact_tie_gpu(qI, rT[n_train:], ql, rl[n_train:], bits, harm, chunk=q_chunk)
    un_t2i = _exact_tie_gpu(qT, rI[n_train:], ql, rl[n_train:], bits, harm, chunk=q_chunk)

    if include_sort_rulers:
        leg_i2t, k5_i2t = _sort_and_5k_gpu(qI, rT, ql, rl, bits, topk=5000, chunk=q_chunk)
        leg_t2i, k5_t2i = _sort_and_5k_gpu(qT, rI, ql, rl, bits, topk=5000, chunk=q_chunk)
    else:
        leg_i2t = leg_t2i = k5_i2t = k5_t2i = 0.0

    del qI, qT, rI, rT, ql, rl, harm
    return dict(
        exact_all=dict(i2t=round(ex_i2t, 2), t2i=round(ex_t2i, 2), avg=round(0.5 * (ex_i2t + ex_t2i), 2)),
        legacy_sort_all=dict(i2t=round(leg_i2t, 2), t2i=round(leg_t2i, 2), avg=round(0.5 * (leg_i2t + leg_t2i), 2)),
        at5k=dict(i2t=round(k5_i2t, 2), t2i=round(k5_t2i, 2), avg=round(0.5 * (k5_i2t + k5_t2i), 2)),
        seen=dict(i2t=round(sn_i2t, 2), t2i=round(sn_t2i, 2), avg=round(0.5 * (sn_i2t + sn_t2i), 2), n_gallery=int(n_train)),
        unseen=dict(i2t=round(un_i2t, 2), t2i=round(un_t2i, 2), avg=round(0.5 * (un_i2t + un_t2i), 2), n_gallery=int(nr - n_train)),
    )


@torch.no_grad()
def gpu_exact_cosine_map(sim: torch.Tensor, rel: torch.Tensor) -> float:
    """512d 连续特征精确余弦检索 mAP@ALL（分块支持超大库）。"""
    nq, nr = sim.shape
    chunk = 256 if nr <= 30000 else 128
    ranks = torch.arange(1, nr + 1, device=sim.device, dtype=torch.float32).unsqueeze(0)
    ap_sum = 0.0
    cnt_valid = 0
    for s in range(0, nq, chunk):
        e = min(nq, s + chunk)
        order = torch.argsort(sim[s:e], dim=1, descending=True)
        rel_sorted = torch.gather(rel[s:e], 1, order).float()
        pos_cnt = rel_sorted.sum(dim=1)
        valid = pos_cnt > 0
        cs = torch.cumsum(rel_sorted, dim=1)
        ap = ((cs / ranks) * rel_sorted).sum(dim=1)[valid] / pos_cnt[valid]
        ap_sum += float(ap.sum().item())
        cnt_valid += int(valid.sum().item())
    return round(100.0 * ap_sum / max(1, cnt_valid), 2)


@torch.no_grad()
def gpu_exact_cosine_map_chunked(
    q_feat: torch.Tensor,
    r_feat: torch.Tensor,
    qL_np: np.ndarray,
    rL_np: np.ndarray,
    device: torch.device,
) -> float:
    """分块精确计算 512d 连续特征余弦检索 mAP@ALL，彻底消除 12w-19w 超大底库矩阵 OOM。"""
    nq, nr = int(q_feat.shape[0]), int(r_feat.shape[0])
    chunk = 128 if nr <= 30000 else 64
    qf = q_feat.to(device=device, dtype=torch.float32)
    rf_t = r_feat.to(device=device, dtype=torch.float32).T
    ql_t = torch.from_numpy(qL_np).to(device=device, dtype=torch.float32)
    rl_t = torch.from_numpy(rL_np).to(device=device, dtype=torch.float32).T
    ranks = torch.arange(1, nr + 1, device=device, dtype=torch.float32).unsqueeze(0)
    ap_sum = 0.0
    cnt_valid = 0
    for s in range(0, nq, chunk):
        e = min(nq, s + chunk)
        sim_c = qf[s:e] @ rf_t
        rel_c = (ql_t[s:e] @ rl_t) > 0
        order = torch.argsort(sim_c, dim=1, descending=True)
        rel_sorted = torch.gather(rel_c, 1, order).float()
        pos_cnt = rel_sorted.sum(dim=1)
        valid = pos_cnt > 0
        cs = torch.cumsum(rel_sorted, dim=1)
        ap = ((cs / ranks) * rel_sorted).sum(dim=1)[valid] / pos_cnt[valid]
        ap_sum += float(ap.sum().item())
        cnt_valid += int(valid.sum().item())
    del qf, rf_t, ql_t, rl_t, ranks
    return round(100.0 * ap_sum / max(1, cnt_valid), 2)


@torch.no_grad()
def encode_image_split(
    model: nn.Module,
    ev_loader: DataLoader,
    n_eval: int,
    device: torch.device,
    hflip: bool = False,
    need_feats: bool = True,
) -> tuple[np.ndarray, torch.Tensor | None, float]:
    model.eval()
    pin = device.type == "cuda"
    t0 = time.monotonic()
    UI = np.empty((n_eval, model.bits), dtype=np.float32)
    FV = torch.empty((n_eval, 512), dtype=torch.float32, device=device) if need_feats else None
    for batch in ev_loader:
        imgs, pos = batch[0], batch[-1]
        imgs = imgs.to(device, non_blocking=pin)
        if hflip:
            imgs = torch.flip(imgs, dims=[3])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=pin):
            uv, _, dv = model.encode_image_hash(imgs, beta=1.0)
        UI[pos.numpy()] = uv.float().cpu().numpy()
        if FV is not None:
            FV[pos.to(device=device, dtype=torch.long)] = dv["f_mod"].float()
    enc_ms = 1000.0 * (time.monotonic() - t0) / max(1, n_eval)
    return UI, FV, round(enc_ms, 4)


@torch.no_grad()
def encode_image_split_multi(
    models: list[nn.Module],
    ev_loader: DataLoader,
    n_eval: int,
    device: torch.device,
    hflip: bool = False,
) -> list[np.ndarray]:
    """单次遍历图像 DataLoader，同步完成多个模型的视觉哈希编码（与逐个调用 encode_image_split 逐比特一致）。"""
    if not models:
        return []
    for m in models:
        m.eval()
    pin = device.type == "cuda"
    bits = int(models[0].bits)
    UIs = [np.empty((n_eval, bits), dtype=np.float32) for _ in models]
    for batch in ev_loader:
        imgs, pos = batch[0], batch[-1]
        imgs = imgs.to(device, non_blocking=pin)
        if hflip:
            imgs = torch.flip(imgs, dims=[3])
        pos_np = pos.numpy()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=pin):
            for m, ui in zip(models, UIs):
                uv, _, _ = m.encode_image_hash(imgs, beta=1.0)
                ui[pos_np] = uv.float().cpu().numpy()
    return UIs


@torch.no_grad()
def encode_text_split(
    model: nn.Module,
    ev_ids_all: torch.Tensor,
    device: torch.device,
    need_feats: bool = True,
) -> tuple[np.ndarray, torch.Tensor | None, float]:
    model.eval()
    pin = device.type == "cuda"
    n_eval = int(ev_ids_all.shape[0])
    t0 = time.monotonic()
    UT = np.empty((n_eval, model.bits), dtype=np.float32)
    FT = torch.empty((n_eval, 512), dtype=torch.float32, device=device) if need_feats else None
    for s in range(0, n_eval, 256):
        ids_b = ev_ids_all[s : s + 256].to(device, non_blocking=pin)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=pin):
            ut, _, dt = model.encode_text_hash(ids_b, beta=1.0)
        UT[s : s + 256] = ut.float().cpu().numpy()
        if FT is not None:
            FT[s : s + 256] = dt["f_mod"].float()
    enc_ms = 1000.0 * (time.monotonic() - t0) / max(1, n_eval)
    return UT, FT, round(enc_ms, 4)


def compute_empty_breakdown(BI: np.ndarray, BT: np.ndarray, qL_np: np.ndarray, rL_np: np.ndarray, texts_multi: list[list[str]], n_q: int) -> dict | None:
    is_emp_ev = np.array([len(str(cs[0]).strip()) == 0 for cs in texts_multi], dtype=bool)
    q_emp = is_emp_ev[:n_q]
    r_emp = is_emp_ev[n_q:]
    if not bool(q_emp.any() or r_emp.any()):
        return None

    def _np_map(qB, rB, qL, rL):
        sim = qB.astype(np.float32) @ rB.astype(np.float32).T
        order = np.argsort(-sim, axis=1, kind="mergesort")
        rel_m = (qL @ rL.T) > 0
        aps = []
        for i in range(len(qB)):
            row = rel_m[i, order[i]]
            cnt = int(row.sum())
            if cnt == 0:
                continue
            aps.append(float((np.cumsum(row)[row] / (np.where(row)[0] + 1)).mean()))
        return round(float(np.mean(aps) * 100.0), 2) if aps else 0.0

    return dict(
        q_empty_cnt=int(q_emp.sum()),
        r_empty_cnt=int(r_emp.sum()),
        i2t_nonempty_gal=_np_map(BI[:n_q], BT[n_q:][~r_emp], qL_np, rL_np[~r_emp]),
        t2i_nonempty_q=_np_map(BT[:n_q][~q_emp], BI[n_q:], qL_np[~q_emp], rL_np),
        t2i_empty_q=_np_map(BT[:n_q][q_emp], BI[n_q:], qL_np[q_emp], rL_np) if bool(q_emp.any()) else None,
    )


def export_53_mat_codes(mat_dir: Path, ds_name: str, bits: int, BI: np.ndarray, BT: np.ndarray, qL_np: np.ndarray, rL_np: np.ndarray, n_q: int):
    tag_map = {
        "mirflickr_24581_53": "mir",
        "mirflickr_20015_raw": "mir20k",
        "mirflickr_20015_1386": "mir1386",
        "coco": "coco",
        "nuswide_21": "nuswide",
    }
    ds_tag = tag_map.get(ds_name, ds_name)
    mat_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "q_img": BI[:n_q].astype(np.float32),
        "q_txt": BT[:n_q].astype(np.float32),
        "r_img": BI[n_q:].astype(np.float32),
        "r_txt": BT[n_q:].astype(np.float32),
        "q_l": qL_np.astype(np.float32),
        "r_l": rL_np.astype(np.float32),
    }
    for task in ("i2t", "t2i"):
        scio.savemat(str(mat_dir / f"{bits}-ours-{ds_tag}-{task}.mat"), payload)


def merge_dual_tower_sd(sd_vis: dict, sd_txt: dict) -> dict:
    """严格单模态双塔异时拼接（视觉塔权重来自视觉最优，文本塔权重来自文本最优）。"""
    merged = copy.deepcopy(sd_vis)
    txt_prefixes = (
        "clip.token_embedding.",
        "clip.positional_embedding",
        "clip.transformer.",
        "clip.ln_final.",
        "clip.text_projection",
        "txt_pool.",
        "txt_hash_head.",
        "txt_aux_64.",
        "bit_decoder_t.",
        "empty_txt_feat",
    )
    for k, v in sd_txt.items():
        if k.startswith(txt_prefixes):
            merged[k] = v.detach().cpu().clone()
    return merged


@torch.no_grad()
def independence_probe(model: nn.Module, batch, device: torch.device, rows: int = 8) -> dict:
    """严格单模态独立性与仅训练期辅助模块零影响校验。"""
    was_train = model.training
    model.eval()
    imgs, ids, _eos, _lbl, _ht, _pos = batch
    k = min(int(rows), int(imgs.shape[0]))
    imgs, ids = imgs[:k].to(device), ids[:k].to(device)
    perm = torch.roll(torch.arange(k, device=device), shifts=1)

    def _sgn(u: torch.Tensor) -> np.ndarray:
        return np.where(u.float().cpu().numpy() >= 0.0, 1, -1).astype(np.int8)

    uI0, uT0 = model.forward_pair(imgs, ids)
    uIs, _, _ = model.encode_image_hash(imgs, beta=1.0)
    uTs, _, _ = model.encode_text_hash(ids, beta=1.0)
    uIp, _ = model.forward_pair(imgs, ids[perm])
    _, uTp = model.forward_pair(imgs[perm], ids)

    joint_sep = bool(np.array_equal(_sgn(uI0), _sgn(uIs)) and np.array_equal(_sgn(uT0), _sgn(uTs)))
    img_inv = bool(np.array_equal(_sgn(uI0), _sgn(uIp)))
    txt_inv = bool(np.array_equal(_sgn(uT0), _sgn(uTp)))

    bak = {}
    for mod_name in AUX_MODULE_NAMES:
        mod = getattr(model, mod_name, None)
        if mod is not None:
            for pn, pv in mod.named_parameters():
                bak[(mod_name, pn)] = pv.detach().clone()
                pv.zero_()
    uIz, _, _ = model.encode_image_hash(imgs, beta=1.0)
    uTz, _, _ = model.encode_text_hash(ids, beta=1.0)
    aux_zero_ok = bool(np.array_equal(_sgn(uIz), _sgn(uIs)) and np.array_equal(_sgn(uTz), _sgn(uTs)))
    for (mod_name, pn), val in bak.items():
        dict(getattr(model, mod_name).named_parameters())[pn].data.copy_(val)

    if was_train:
        model.train()
    passed = joint_sep and img_inv and txt_inv and aux_zero_ok
    assert passed, f"Independence probe failed: {joint_sep}, {img_inv}, {txt_inv}, {aux_zero_ok}"
    return dict(
        passed=passed,
        joint_and_separate_exact=joint_sep,
        image_invariant_to_shuffled_text=img_inv,
        text_invariant_to_shuffled_image=txt_inv,
        aux_zero_exact=aux_zero_ok,
        rows=k,
    )


@torch.no_grad()
def eval_multiview_botf4_hflip(
    model: nn.Module,
    ev_ds: CMHDataset,
    ev_loader: DataLoader,
    ev_raw_texts: list[str],
    ev_words_list: list[list[str]],
    UI_rel: np.ndarray,
    UT_rel: np.ndarray,
    qL_np: np.ndarray,
    rL_np: np.ndarray,
    n_q: int,
    n_tr: int,
    n_eval: int,
    ds_name: str,
    bits: int,
    run_dir: Path,
    base_avg: float,
    device: torch.device,
) -> dict:
    """严格单模态确定性多视角探测（图像 HFlip + 文本 4-View 词序聚合）。"""
    UI_flip, _, _ = encode_image_split(model, ev_loader, n_eval, device, hflip=True)
    BI_rel = np.where(UI_rel >= 0.0, 1, -1).astype(np.int8)
    BI_hf_code = np.where(0.5 * (UI_rel + UI_flip) >= 0.0, 1, -1).astype(np.int8)

    v4_ids_list = make_4view_ids(ev_ds, ev_raw_texts, ev_words_list)
    UT_views = [UT_rel]
    for vi in range(1, 4):
        UT_views.append(encode_text_split(model, v4_ids_list[vi], device)[0])

    is_multi = np.array([len(w) >= 4 for w in ev_words_list], dtype=bool)
    UT_4c = np.where(is_multi[:, None], 0.40 * UT_views[0] + 0.20 * UT_views[1] + 0.20 * UT_views[2] + 0.20 * UT_views[3], UT_rel)
    BT_4c = np.where(UT_4c >= 0.0, 1, -1).astype(np.int8)

    mv_botf4 = eval_hamming_multi_ruler_gpu(BI_rel[:n_q], BT_4c[:n_q], BI_rel[n_q:], BT_4c[n_q:], qL_np, rL_np, n_tr, device, include_sort_rulers=True)
    mv_hf_botf4 = eval_hamming_multi_ruler_gpu(BI_hf_code[:n_q], BT_4c[:n_q], BI_hf_code[n_q:], BT_4c[n_q:], qL_np, rL_np, n_tr, device, include_sort_rulers=True)

    if mv_hf_botf4["legacy_sort_all"]["avg"] > float(base_avg):
        export_53_mat_codes(run_dir / "mats_53_mv", ds_name, bits, BI_hf_code, BT_4c, qL_np, rL_np, n_q)

    return dict(
        botf4_code_4222=dict(metrics=mv_botf4, health=code_health(BT_4c), empty_breakdown=compute_empty_breakdown(BI_rel, BT_4c, qL_np, rL_np, ev_ds.texts_multi, n_q)),
        hflip_botf4_code_4222=dict(metrics=mv_hf_botf4, empty_breakdown=compute_empty_breakdown(BI_hf_code, BT_4c, qL_np, rL_np, ev_ds.texts_multi, n_q)),
    )
