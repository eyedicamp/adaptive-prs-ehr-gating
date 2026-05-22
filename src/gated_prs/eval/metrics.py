from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def safe_auprc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, p))


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y).astype(float)
    p = np.asarray(p).astype(float)
    return float(np.mean((p - y) ** 2))


def ece_uniform(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> Tuple[float, float]:
    """ECE/MCE with uniform bins over [0,1]."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    N = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        mask = (p >= lo) & (p < hi) if i < n_bins-1 else (p >= lo) & (p <= hi)
        if not np.any(mask):
            continue
        frac = mask.mean()
        acc = y[mask].mean()
        conf = p[mask].mean()
        gap = abs(acc - conf)
        ece += frac * gap
        mce = max(mce, gap)
    return float(ece), float(mce)


def ece_quantile(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> Tuple[float, float]:
    """ECE/MCE with quantile bins (equal counts)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    order = np.argsort(p)
    y = y[order]
    p = p[order]
    N = len(y)
    ece = 0.0
    mce = 0.0
    for b in range(n_bins):
        s = int(b * N / n_bins)
        e = int((b + 1) * N / n_bins) if b < n_bins-1 else N
        if e <= s:
            continue
        acc = y[s:e].mean()
        conf = p[s:e].mean()
        gap = abs(acc - conf)
        frac = (e - s) / N
        ece += frac * gap
        mce = max(mce, gap)
    return float(ece), float(mce)


def compute_all(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> Dict[str, float]:
    auroc = safe_auc(y, p)
    auprc = safe_auprc(y, p)
    brier = brier_score(y, p)
    ece_u, mce_u = ece_uniform(y, p, n_bins=n_bins)
    ece_q, mce_q = ece_quantile(y, p, n_bins=n_bins)
    return {
        "AUROC": auroc,
        "AUPRC": auprc,
        "Brier": brier,
        "ECE(uniform)": ece_u,
        "MCE(uniform)": mce_u,
        "qECE": ece_q,
        "qMCE": mce_q,
    }
