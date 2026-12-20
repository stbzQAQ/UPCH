# UPCH: Unified Prior-Preserving Cross-Modal Hashing with Directional Smooth-AP and Offline Weight Fusion

> **Review-Stage Release Notice (Double-Anonymized Submission)**  
> During peer review, this repository provides the **core model architecture**, **complete training objectives**, **unified GPU retrieval evaluators**, and **raw experimental metric snapshots** for transparent verification of the methodology and reported results.  
> The **full end-to-end training pipeline, dataset preparation scripts, and trained model checkpoints** will be released publicly upon paper acceptance.

![UPCH Framework](assets/upch_framework.png)

## Overview

**UPCH** (*Unified Prior-Preserving Cross-Modal Hashing*) strengthens compact CLIP-based $K$-bit binary codes ($K \in \{16, 32, 64\}$) entirely during training and post-training weight merging while keeping test-time visual and textual inference strictly decoupled with zero cross-branch input dependency.

- **Core Engine — Directional Smooth-AP + Offline Weight Fusion (*Sym-HBAP + PA-Opt + WiSE-FT*)**: Combines directionally weighted four-way smooth Hamming Average Precision with modality-aware LLRD, decoupled L2-SP anchoring, and offline selective backbone interpolation without modifying the inference graph.
- **Adaptive Enhancements — Queue Expansion, Graded Ranking, Geometry & Empty-Text Bypass**: Adds a detached online FIFO hash queue, in-batch Jaccard-graded ranking ($\mathcal{L}_{\text{grad}}$), Welch-referenced proxy separation with queue covariance decorrelation ($\mathcal{L}_{\text{geo}}$), and a learned prototype bypass for zero-token captions ($\mathcal{L}_{\text{emp}}$).

## Repository Contents & Paper Mapping

| File | Scope | Paper Equations / Sections |
|---|---|---|
| [`models/cmh_net.py`](models/cmh_net.py) | CLIP ViT-B/32 dual encoders, Residual Hash Heads, forward-blended STE, Explicit Empty-Text Bypass, training-only auxiliary heads | Eq. (1)–(2), §3.1, §3.3 |
| [`losses/objectives.py`](losses/objectives.py) | `MaskedOnlineHashQueue`, Sym-HBAP Smooth-AP, Jaccard graded ranking, Welch-referenced proxy separation, queue covariance decorrelation, empty-text prior alignment | Eq. (3)–(8), §3.2–3.3 |
| [`eval/evaluator.py`](eval/evaluator.py) | Deterministic stable-sort mAP@ALL, tie-aware analytical EXACT mAP@ALL, truncated mAP@5000, UNSEEN evaluation, empirical codeword entropy | §4.1, Tables 3–9 |
| [`results/upch224_metrics.json`](results/upch224_metrics.json) | Main 9-cell benchmark metrics across MIRFLICKR-25K, MS-COCO, and NUS-WIDE-21 | Tables 3–4 |
| [`results/abl224_avgopt_unified.json`](results/abl224_avgopt_unified.json) | Unified `AvgOpt` 9-cell controlled ablation and codeword entropy metrics | Tables 5–6, Fig. 3 |
| [`results/disjoint_wise_val.json`](results/disjoint_wise_val.json) | Disjoint-validation `WiSE-FT` coefficient selection verification across 7 fixed 16-bit EMA checkpoints | Table 9, §4.5 |
| [`results/fig5_real_data.json`](results/fig5_real_data.json) | Empirical bit-correlation matrices and `mAP@5000` measurements | Fig. 5, §4.4 |
| [`results/p02_ranking_ablation.json`](results/p02_ranking_ablation.json) | Controlled 16-bit $2\times2$ ranking component ablation (`In-Batch AP`, `w/o Queue`, `w/o GradedRank`) | Table 7, §4.3 |
| [`results/p01_disjoint_val_selection.json`](results/p01_disjoint_val_selection.json) | End-to-end 16-bit disjoint-validation epoch & WiSE-FT selection results | Table 10, §4.5 |

## Key Experimental Summary

### 1. Main Benchmark Results (`mAP@ALL`, %, unified CLIP ViT-B/32 splits, `seed=1814`)

| Dataset | Bits | Deterministic `AvgOpt` ($I{\to}T / T{\to}I$) | Tie-Aware `EXACT` | Gain vs. Strongest Baseline (`AvgOpt` / `EXACT`) |
|---|:---:|:---:|:---:|:---:|
| MIRFLICKR-25K | 16 | **85.60** (86.29 / 84.91) | **85.26** | +1.87 / +1.88 |
| MIRFLICKR-25K | 32 | **86.67** (87.42 / 85.91) | **86.45** | +1.35 / +1.39 |
| MIRFLICKR-25K | 64 | **87.08** (87.78 / 86.39) | **86.97** | +0.83 / +0.88 |
| MS-COCO       | 16 | **76.90** (76.53 / 77.26) | **76.86** | +6.21 / +6.22 |
| MS-COCO       | 32 | **80.06** (79.42 / 80.70) | **80.04** | +4.55 / +4.54 |
| MS-COCO       | 64 | **82.01** (81.12 / 82.91) | **82.00** | +3.73 / +3.73 |
| NUS-WIDE-21   | 16 | **74.66** (74.02 / 75.30) | **74.47** | +1.47 / +1.47 |
| NUS-WIDE-21   | 32 | **76.18** (75.55 / 76.80) | **76.04** | +1.56 / +1.48 |
| NUS-WIDE-21   | 64 | **76.74** (76.24 / 77.24) | **76.66** | +1.06 / +1.06 |

### 2. 16-Bit Three-Seed Replication (`seed ∈ {1814, 2025, 2026}`, Mean ± SD, %)

| Dataset | `AvgOpt` | `EXACT` | `UNSEEN` | `WiSE-FT ΔAvg` |
|---|:---:|:---:|:---:|:---:|
| MIRFLICKR-25K | 85.37 ± 0.21 | 85.05 ± 0.21 | 81.69 ± 0.23 | +0.18 ± 0.03 |
| MS-COCO       | 76.49 ± 0.44 | 76.45 ± 0.44 | 76.25 ± 0.44 | +0.24 ± 0.01 |
| NUS-WIDE-21   | 74.60 ± 0.71 | 74.40 ± 0.70 | 73.91 ± 0.70 | +0.44 ± 0.02 |

### 3. 16-Bit $2\times2$ Ranking Component Ablation (`AvgOpt mAP@ALL`, %, `seed=1814`)

| Variant | MIRFLICKR-25K | MS-COCO | NUS-WIDE-21 |
|---|:---:|:---:|:---:|
| `w/o L_rank` (reference) | 82.02 | 69.36 | 72.40 |
| `In-Batch AP Only` | **85.78** (+3.76) | 76.82 (+7.46) | 74.76 (+2.36) |
| `w/o Queue` *(+GradedRank)* | 85.76 / 85.63* | 76.60 | 74.70 |
| `w/o GradedRank` *(+Queue)* | 85.60 | 76.73 | **74.83** |
| `UPCH (Full)` | 85.60 | **76.90** | 74.66 |

*\*MIR-16b shows both `queue_size=0` (85.76%, also shrinking $\mathcal{L}_{\text{emp}}$ pool) and pure `ap_use_queue=0` (85.63%, keeping $\mathcal{L}_{\text{emp}}$ pool).*

### 4. End-to-End 16-Bit Disjoint-Validation Model Selection (`n_val=1000`, `seed=1814`)

| Dataset | Method | Val-Selected Ep / ($\alpha_I, \alpha_T$) | Val mAP | Test mAP (`AvgOpt`) | `EXACT` | `UNSEEN` | Δ vs. Baseline |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| MIRFLICKR-25K | DDSPH | ep40 / — | 83.94 | 83.56 | 83.21 | 79.61 | — |
| MIRFLICKR-25K | **UPCH (Full)** | ep35 / (0.75, 0.92) | 85.84 | **85.51** *(EMA 85.27)* | **85.18** | **81.74** | **+1.95** |
| MS-COCO | DSPH | ep10 / — | 69.95 | 70.69 | 70.64 | 70.49 | — |
| MS-COCO | **UPCH (Full)** | ep15 / (0.75, 0.85) | 76.03 | **76.90** *(EMA 76.66)* | **76.86** | **76.66** | **+6.21** |
| NUS-WIDE-21 | DDSPH | ep40 / — | 73.06 | 72.97 | 72.80 | 72.30 | — |
| NUS-WIDE-21 | **UPCH (Full)** | ep15 / (0.75, 0.75) | 74.79 | **74.66** *(EMA 74.22)* | **74.47** | **73.98** | **+1.69** |

### 5. Roadmap for Full Open-Source Release
- [x] Core model architecture (`models/cmh_net.py`), loss objectives (`losses/objectives.py`), unified GPU evaluator (`eval/evaluator.py`), and JSON result snapshots (`results/`)
- [ ] Full training entrypoints (`train.py`, `train_baseline.py`), split-index manifests (`seed=1814/2025/2026`), and pretrained checkpoints *(scheduled for public release upon acceptance)*

## License
Released under the [MIT License](LICENSE).
