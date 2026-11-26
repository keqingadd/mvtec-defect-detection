"""评估指标：图像级 AUROC、像素级 AUROC、按阈值算的 F1。纯 numpy 实现。"""
from __future__ import annotations

import numpy as np


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney U 形式的 AUROC，正确处理并列分数（用平均秩）。"""
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < scores.size:
        j = i
        while j + 1 < scores.size and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    rank_pos = ranks[labels == 1].sum()
    return float((rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pixel_auc(labels: np.ndarray, score_maps: np.ndarray) -> float:
    """labels: [N, H, W] uint8；score_maps: [N, H, W] float。直接展平算 AUROC。"""
    return roc_auc(np.asarray(labels).reshape(-1), np.asarray(score_maps).reshape(-1))


def best_f1(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """在分数上扫一遍阈值，返回 (best_f1, threshold)。"""
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    cand = np.unique(np.round(np.quantile(scores, np.linspace(0, 1, 512)), 6))
    best = (0.0, 0.0)
    for t in cand:
        pred = (scores >= t).astype(np.int64)
        tp = int(((pred == 1) & (labels == 1)).sum())
        fp = int(((pred == 1) & (labels == 0)).sum())
        fn = int(((pred == 0) & (labels == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best[0]:
            best = (float(f1), float(t))
    return best
