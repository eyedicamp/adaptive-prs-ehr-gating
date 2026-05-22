#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from gated_prs.config import load_config
from gated_prs.utils.paths import RunPaths, find_project_root


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate endpoint-specific experiment results.")
    parser.add_argument(
        "--configs",
        type=str,
        nargs="+",
        default=["configs/mi_stroke.yaml", "configs/hf.yaml"],
        help="Endpoint config files to summarize.",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["LR_EHR", "LR_EHR_PRS_concat", "GATING_2EXPERT"],
        help="Models to include in summary plots.",
    )
    parser.add_argument(
        "--summary-dir",
        type=str,
        default="outputs/runs/endpoint_priority1_summary",
        help="Directory for aggregated tables and plots.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional seed subset to keep when summarizing metrics.",
    )
    return parser.parse_args()


def metric_file_for_model(run_dir: Path, model: str) -> Path:
    if model.startswith("LR_"):
        return run_dir / "metrics_lr.csv"
    return run_dir / f"metrics_{model.lower()}.csv"


def load_metrics(run_dir: Path, endpoint: str, models: List[str]) -> pd.DataFrame:
    rows = []
    for model in models:
        path = metric_file_for_model(run_dir, model)
        df = pd.read_csv(path)
        df = df[df["model"] == model].copy()
        df["endpoint"] = endpoint
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def add_errorbar_plot(ax, df: pd.DataFrame, metric: str, title: str):
    order = ["LR_EHR", "LR_EHR_PRS_concat", "GATING_2EXPERT"]
    colors = {"mi_stroke": "#1b9e77", "hf": "#d95f02"}
    x_positions = {model: idx for idx, model in enumerate(order)}
    offsets = {"mi_stroke": -0.12, "hf": 0.12}

    for endpoint in ["mi_stroke", "hf"]:
        sub = df[df["endpoint"] == endpoint]
        for _, row in sub.iterrows():
            x = x_positions[row["model"]] + offsets.get(endpoint, 0.0)
            ax.errorbar(
                x=x,
                y=row[f"{metric}_mean"],
                yerr=row[f"{metric}_sd"],
                fmt="o",
                capsize=4,
                color=colors[endpoint],
                label=endpoint if row["model"] == order[0] else None,
            )

    ax.set_xticks(list(x_positions.values()))
    ax.set_xticklabels(order, rotation=15)
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(frameon=False)


def plot_dca(summary_dir: Path, dca_frames: List[pd.DataFrame]):
    fig, axes = plt.subplots(1, len(dca_frames), figsize=(12, 4), sharey=True)
    if len(dca_frames) == 1:
        axes = [axes]
    for ax, df in zip(axes, dca_frames):
        endpoint = df["endpoint"].iloc[0]
        for model, sub in df.groupby("model"):
            ax.plot(sub["threshold"], sub["net_benefit"], label=model)
        ax.axhline(0.0, color="black", linestyle=":", linewidth=1)
        ax.set_title(endpoint)
        ax.set_xlabel("Threshold")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Net benefit")
    axes[-1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(summary_dir / "dca_endpoint_comparison.png", dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    root = find_project_root(Path.cwd())
    summary_dir = (root / args.summary_dir).resolve()
    summary_dir.mkdir(parents=True, exist_ok=True)

    endpoint_rows = []
    metrics_frames = []
    dca_frames = []

    for config_path in args.configs:
        cfg = load_config(config_path)
        run_paths = RunPaths.from_root(root, cfg.run_name)
        endpoint = Path(config_path).stem

        metrics_frames.append(load_metrics(run_paths.run_dir, endpoint, args.models))

        split_summary = pd.read_csv(Path(cfg.data.splits_dir) / "../split_summary.csv")
        split_summary["endpoint"] = endpoint
        endpoint_rows.append(split_summary)

        dca_path = run_paths.run_dir / "decision" / "dca.csv"
        if dca_path.exists():
            dca = pd.read_csv(dca_path)
            dca["endpoint"] = endpoint
            dca_frames.append(dca)

    metrics_all = pd.concat(metrics_frames, ignore_index=True)
    if args.seeds is not None:
        metrics_all = metrics_all[metrics_all["seed"].isin(args.seeds)].copy()
    metrics_all.to_csv(summary_dir / "endpoint_model_seed_metrics.csv", index=False)
    metrics_summary = (
        metrics_all.groupby(["endpoint", "model"])
        .agg(
            test_AUROC_mean=("test_AUROC", "mean"),
            test_AUROC_sd=("test_AUROC", "std"),
            test_AUPRC_mean=("test_AUPRC", "mean"),
            test_AUPRC_sd=("test_AUPRC", "std"),
            test_Brier_mean=("test_Brier", "mean"),
            test_Brier_sd=("test_Brier", "std"),
            test_qECE_mean=("test_qECE", "mean"),
            test_qECE_sd=("test_qECE", "std"),
        )
        .reset_index()
    )
    metrics_summary.to_csv(summary_dir / "endpoint_model_summary.csv", index=False)

    endpoint_summary = pd.concat(endpoint_rows, ignore_index=True)
    endpoint_summary.to_csv(summary_dir / "endpoint_split_summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    add_errorbar_plot(axes[0], metrics_summary, "test_AUROC", "Test AUROC")
    add_errorbar_plot(axes[1], metrics_summary, "test_AUPRC", "Test AUPRC")
    add_errorbar_plot(axes[2], metrics_summary, "test_Brier", "Test Brier")
    fig.tight_layout()
    fig.savefig(summary_dir / "endpoint_model_performance.png", dpi=200)
    plt.close(fig)

    cohort_for_plot = (
        endpoint_summary[endpoint_summary["file"].isin(["test_eids_labels.csv", "seed0_train_eids_labels.csv", "seed0_val_eids_labels.csv"])]
        .copy()
    )
    label_map = {
        "test_eids_labels.csv": "test",
        "seed0_train_eids_labels.csv": "train(seed0)",
        "seed0_val_eids_labels.csv": "val(seed0)",
    }
    cohort_for_plot["split"] = cohort_for_plot["file"].map(label_map)
    fig, ax = plt.subplots(figsize=(7, 4))
    pivot = cohort_for_plot.pivot(index="endpoint", columns="split", values="positives")
    pivot.plot(kind="bar", ax=ax, rot=0, color=["#4c78a8", "#f58518", "#54a24b"])
    ax.set_ylabel("Positive cases")
    ax.set_title("Endpoint event counts")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(summary_dir / "endpoint_event_counts.png", dpi=200)
    plt.close(fig)

    if dca_frames:
        plot_dca(summary_dir, dca_frames)

    print(f"Saved endpoint summary outputs to {summary_dir}")


if __name__ == "__main__":
    main()
