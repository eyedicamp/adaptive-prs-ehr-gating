from __future__ import annotations
from typing import Callable, Dict
import numpy as np
from tqdm.auto import tqdm


def paired_bootstrap_diff(
    y: np.ndarray,
    pA: np.ndarray,
    pB: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 5000,
    seed: int = 0,
    show_progress: bool = True,
) -> Dict:
    """Paired bootstrap for delta = metric(B) - metric(A)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    pA = np.asarray(pA)
    pB = np.asarray(pB)
    assert len(y) == len(pA) == len(pB)

    N = len(y)
    deltas = np.empty(n_boot, dtype=np.float64)
    it = range(n_boot)
    if show_progress:
        it = tqdm(it, desc="paired bootstrap", leave=False)

    for i in it:
        idx = rng.integers(0, N, size=N)  # sample with replacement
        ya = y[idx]
        # skip resamples with single class for AUROC/AUPRC
        if len(np.unique(ya)) < 2:
            deltas[i] = np.nan
            continue
        mA = metric_fn(ya, pA[idx])
        mB = metric_fn(ya, pB[idx])
        deltas[i] = mB - mA

    deltas = deltas[~np.isnan(deltas)]
    if len(deltas) == 0:
        return {
            "n_boot_used": 0,
            "mean": np.nan,
            "median": np.nan,
            "ci_2.5": np.nan,
            "ci_97.5": np.nan,
            "ci": [np.nan, np.nan],
            "p_one_sided_delta_gt0": np.nan,
        }

    ci_lo, ci_hi = np.quantile(deltas, [0.025, 0.975])

    # one-sided p-value for H1: delta > 0  (p-value = P(delta <= 0))
    p_one = float(np.mean(deltas <= 0.0))

    return {
        "n_boot_used": int(len(deltas)),
        "mean": float(np.mean(deltas)),
        "median": float(np.median(deltas)),
        "ci_2.5": float(ci_lo),
        "ci_97.5": float(ci_hi),
        "ci": [float(ci_lo), float(ci_hi)],
        "p_one_sided_delta_gt0": p_one,
    }


def bootstrap_diff_scalar(
    y: np.ndarray,
    p_before: np.ndarray,
    p_after: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 5000,
    seed: int = 0,
    show_progress: bool = True,
) -> Dict:
    """Bootstrap CI for diff = metric(after) - metric(before)."""
    return paired_bootstrap_diff(
        y, p_before, p_after, metric_fn,
        n_boot=n_boot, seed=seed, show_progress=show_progress
    )
