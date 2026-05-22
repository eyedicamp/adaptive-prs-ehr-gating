from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def net_benefit(y: np.ndarray, p: np.ndarray, thresh: float) -> float:
    """Standard DCA net benefit: TP/N - FP/N * (pt/(1-pt))."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    pred = (p >= thresh).astype(int)
    tp = (pred & (y == 1)).sum()
    fp = (pred & (y == 0)).sum()
    n = len(y)
    if thresh >= 1.0:
        return 0.0
    weight = thresh / (1.0 - thresh)
    return float(tp / n - weight * fp / n)


def dca_table(y: np.ndarray, p: np.ndarray, thresholds: Iterable[float]) -> pd.DataFrame:
    rows = []
    for threshold in thresholds:
        rows.append(
            {
                "threshold": float(threshold),
                "net_benefit": net_benefit(y, p, float(threshold)),
            }
        )
    return pd.DataFrame(rows)
