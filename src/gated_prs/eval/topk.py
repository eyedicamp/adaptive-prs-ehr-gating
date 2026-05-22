from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


def topk_table(y: np.ndarray, p: np.ndarray, k_percents: List[float], tag: str = "") -> pd.DataFrame:
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    N = len(y)
    base = y.mean()
    order = np.argsort(-p)
    rows = []
    for k in k_percents:
        n_top = int(np.ceil(N * (k/100.0)))
        idx = order[:n_top]
        tp = int(y[idx].sum())
        event_rate = float(y[idx].mean()) if n_top > 0 else float("nan")
        recall = float(tp / y.sum()) if y.sum() > 0 else float("nan")
        lift = float(event_rate / base) if base > 0 else float("nan")
        thr = float(p[idx][-1]) if n_top > 0 else float("nan")
        rows.append({
            "tag": tag,
            "k_percent": k,
            "n_top": n_top,
            "tp_in_top": tp,
            "event_rate_in_top": event_rate,
            "recall_at_top": recall,
            "lift_vs_base": lift,
            "cutoff_threshold": thr,
            "mean_pred_top": float(p[idx].mean()),
            "median_pred_top": float(np.median(p[idx])),
        })
    return pd.DataFrame(rows)


def topk_delta_table(y: np.ndarray, pA: np.ndarray, pB: np.ndarray, k_percents: List[float],
                     nameA: str = "A", nameB: str = "B", tag: str = "") -> pd.DataFrame:
    tA = topk_table(y, pA, k_percents, tag=f"{tag}:{nameA}")
    tB = topk_table(y, pB, k_percents, tag=f"{tag}:{nameB}")
    m = tA.merge(tB, on="k_percent", suffixes=(f"_{nameA}", f"_{nameB}"))
    for col in ["tp_in_top", "event_rate_in_top", "recall_at_top", "lift_vs_base"]:
        m[f"d_{col}({nameB}-{nameA})"] = m[f"{col}_{nameB}"] - m[f"{col}_{nameA}"]
    return m
