from __future__ import annotations
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def plot_individual_contribs(
    df: pd.DataFrame,
    sort_by: str = "w_prs",
    top_k: int = 20,
    contrib_ehr_col: str = "contrib_ehr",
    contrib_prs_col: str = "contrib_prs",
    label_col: Optional[str] = None,
    title: str = "Expert contribution (top-k)",
    save_path: Optional[str | Path] = None,
) -> plt.Axes:
    """
    수평 stacked bar로 개별 샘플의 PRS/EHR 기여를 시각화.
    sort_by: w_prs 또는 p_mix 등 원하는 정렬 기준.
    """
    cols_needed = [contrib_ehr_col, contrib_prs_col, sort_by]
    for c in cols_needed:
        if c not in df.columns:
            raise ValueError(f"Missing column '{c}' in df (needed for plotting).")

    d = df.copy()
    d = d.sort_values(sort_by, ascending=False).head(top_k)
    labels = d[label_col].astype(str) if label_col and label_col in d.columns else d.index.astype(str)

    plt.figure(figsize=(8, max(4, 0.35 * len(d))))
    y_pos = np.arange(len(d))
    plt.barh(y_pos, d[contrib_ehr_col], color="#4C78A8", label="EHR contrib")
    plt.barh(y_pos, d[contrib_prs_col], left=d[contrib_ehr_col], color="#F58518", label="PRS contrib")
    plt.yticks(y_pos, labels)
    plt.xlabel("logit contribution")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200)
    return plt.gca()


def plot_group_deciles(
    df: pd.DataFrame,
    w_col: str = "w_prs",
    contrib_ehr_col: str = "contrib_ehr",
    contrib_prs_col: str = "contrib_prs",
    n_bins: int = 10,
    title: str = "Contribution by w_prs decile",
    save_path: Optional[str | Path] = None,
) -> plt.Axes:
    """
    w_prs decile별 평균 기여를 라인 플롯으로 보여줌.
    """
    for c in [w_col, contrib_ehr_col, contrib_prs_col]:
        if c not in df.columns:
            raise ValueError(f"Missing column '{c}' for decile plot.")

    d = df.copy()
    d["w_bin"] = pd.qcut(d[w_col], q=n_bins, duplicates="drop")
    g = d.groupby("w_bin")[[contrib_ehr_col, contrib_prs_col]].mean().reset_index()
    # bin midpoints for x-axis
    mids = d.groupby("w_bin")[w_col].mean().reset_index(drop=True)

    plt.figure(figsize=(7, 4.5))
    plt.plot(mids, g[contrib_ehr_col], marker="o", label="EHR contrib")
    plt.plot(mids, g[contrib_prs_col], marker="o", label="PRS contrib")
    plt.xlabel("w_prs (bin mean)")
    plt.ylabel("mean contribution (logit)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200)
    return plt.gca()


def plot_w_hist_by_outcome(
    df: pd.DataFrame,
    w_col: str = "w_prs",
    y_col: str = "y_true",
    bins: int = 30,
    title: str = "w_prs distribution by outcome",
    save_path: Optional[str | Path] = None,
) -> plt.Axes:
    if w_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"df must contain {w_col} and {y_col}.")
    plt.figure(figsize=(7, 4))
    for label, color in [(0, "#4C78A8"), (1, "#E45756")]:
        subset = df[df[y_col] == label]
        plt.hist(subset[w_col], bins=bins, alpha=0.5, label=f"{y_col}={label}", color=color)
    plt.xlabel(w_col)
    plt.ylabel("Count")
    plt.title(title)
    plt.grid(True, alpha=0.2)
    plt.legend()
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200)
    return plt.gca()
