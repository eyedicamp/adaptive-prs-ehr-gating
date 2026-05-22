from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt


PERFECT_COLOR = "#7f7f7f"
RAW_COLOR = "#1f77b4"
ISO_COLOR = "#ff7f0e"


def _as_binary_labels(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    if y.dtype == bool:
        return y.astype(int)
    return (y > 0).astype(int)


def _curve_role(name: str) -> str:
    key = str(name).lower()
    if "raw" in key or "uncal" in key:
        return "raw"
    if "iso" in key:
        return "iso"
    return "other"


def _curve_label(role: str, original: str) -> str:
    if role == "raw":
        return "Uncalibrated"
    if role == "iso":
        return "Isotonic calibrated"
    return str(original)


def _curve_style(role: str) -> Dict[str, str]:
    if role == "raw":
        return {"color": RAW_COLOR, "linestyle": "--", "marker": "o"}
    if role == "iso":
        return {"color": ISO_COLOR, "linestyle": "-", "marker": "s"}
    return {"linestyle": "-", "marker": "o"}


def calibration_curve_quantile(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> Tuple[np.ndarray, np.ndarray]:
    y = _as_binary_labels(y)
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    y = y[order]
    p = p[order]
    N = len(y)
    mean_p = []
    frac_pos = []
    for b in range(n_bins):
        s = int(b * N / n_bins)
        e = int((b + 1) * N / n_bins) if b < n_bins-1 else N
        if e <= s:
            continue
        mean_p.append(p[s:e].mean())
        frac_pos.append(y[s:e].mean())
    return np.array(mean_p, dtype=float), np.array(frac_pos, dtype=float)


def plot_calibration(
    y: np.ndarray,
    curves: Dict[str, np.ndarray],
    n_bins: int = 15,
    title: str = "Calibration curve",
    xlim: Tuple[float, float] = (0.0, 1.0),
    ylim: Tuple[float, float] = (0.0, 1.0),
    add_inset: bool = False,
    save_path: Optional[str | Path] = None,
):
    y_bin = _as_binary_labels(y)

    fig, ax = plt.subplots(figsize=(7, 6))

    handles: Dict[str, object] = {}
    perfect_line, = ax.plot(
        [0.0, 1.0], [0.0, 1.0],
        linestyle="--", color=PERFECT_COLOR, linewidth=1.2,
        label="Perfectly calibrated",
    )
    handles["Perfectly calibrated"] = perfect_line

    for name, p in curves.items():
        role = _curve_role(name)
        label = _curve_label(role, name)
        style = _curve_style(role)
        mp, fp = calibration_curve_quantile(y_bin, p, n_bins=n_bins)
        if len(mp) == 0:
            continue
        line, = ax.plot(
            mp, fp,
            linewidth=1.6,
            markersize=6,
            **style,
            label=label,
        )
        handles[label] = line

    ax.set_title(title)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.3)

    legend_order = ["Perfectly calibrated", "Uncalibrated", "Isotonic calibrated"]
    legend_handles = [handles[k] for k in legend_order if k in handles]
    legend_labels = [k for k in legend_order if k in handles]
    if legend_handles:
        ax.legend(legend_handles, legend_labels, loc="upper left")

    if add_inset and (xlim[1] <= 0.25 and ylim[1] <= 0.25):
        inset = ax.inset_axes([0.57, 0.03, 0.40, 0.41])
        inset.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color=PERFECT_COLOR, linewidth=0.9)
        for name, p in curves.items():
            role = _curve_role(name)
            style = _curve_style(role)
            mp, fp = calibration_curve_quantile(y_bin, p, n_bins=n_bins)
            if len(mp) == 0:
                continue
            inset.plot(mp, fp, linewidth=1.3, markersize=3.8, **style)
        inset.set_xlim(0.0, 1.0)
        inset.set_ylim(0.0, 1.0)
        inset.grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200)
    return ax


def plot_pred_hist(
    curves: Dict[str, np.ndarray] | np.ndarray,
    maybe_curves: Optional[Dict[str, np.ndarray]] = None,
    bins: int = 50,
    title: str = "Prediction distribution",
    save_path: Optional[str | Path] = None,
):
    """
    Plot prediction histograms.
    Backward-compatible call patterns:
      - plot_pred_hist({"modelA": pA, "modelB": pB}, bins=50)
      - plot_pred_hist(y_test, {"modelA": pA, "modelB": pB}, bins=50)  # legacy (y is ignored)
    """
    # tolerate legacy call where the first arg was y_true and the second arg the curves dict
    if isinstance(curves, dict):
        curve_dict = curves
    elif isinstance(maybe_curves, dict):
        curve_dict = maybe_curves
    else:
        raise ValueError("plot_pred_hist expects a dict of name->probs (optionally with y as first arg).")

    plt.figure(figsize=(7, 4))
    for name, p in curve_dict.items():
        plt.hist(p, bins=bins, alpha=0.5, label=name)
    plt.title(title)
    plt.xlabel("Predicted probability")
    plt.ylabel("Count")
    plt.grid(True, alpha=0.2)
    plt.legend()
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200)
    return plt.gca()
