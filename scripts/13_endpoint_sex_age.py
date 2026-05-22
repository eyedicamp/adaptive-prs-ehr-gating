#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from gated_prs.config import load_config
from gated_prs.data.io import load_ehr
from gated_prs.eval.ensemble import build_ensemble
from gated_prs.eval.metrics import compute_all
from gated_prs.interpret.gate_weight import attach_age_sex
from gated_prs.utils.paths import RunPaths, find_project_root


def parse_args():
    parser = argparse.ArgumentParser(
        description="Endpoint-specific sex/age subgroup analysis for gating PRS reliance."
    )
    parser.add_argument(
        "--configs",
        type=str,
        nargs="+",
        default=["configs/mi_stroke.yaml", "configs/hf.yaml"],
        help="Endpoint config files.",
    )
    parser.add_argument(
        "--summary-dir",
        type=str,
        default="outputs/runs/endpoint_sex_age_summary",
        help="Directory for combined tables and plots.",
    )
    parser.add_argument(
        "--n-age-bins",
        type=int,
        default=5,
        help="Number of quantile bins for age.",
    )
    return parser.parse_args()


def label_sex(value: int) -> str:
    return {0: "Female", 1: "Male"}.get(int(value), str(value))


def compute_group_metrics(df: pd.DataFrame, endpoint: str, group_name: str, group_col: str, n_bins: int) -> pd.DataFrame:
    rows = []
    for group_value, sub in df.groupby(group_col, observed=False):
        y = sub["y_true"].to_numpy(int)
        for model_name, prob_col in [("LR_EHR", "p_ehr"), ("GATING_2EXPERT", "p_gate")]:
            metrics = compute_all(y, sub[prob_col].to_numpy(float), n_bins=n_bins)
            rows.append(
                {
                    "endpoint": endpoint,
                    "group_name": group_name,
                    "group_value": str(group_value),
                    "model": model_name,
                    "n": len(sub),
                    "events": int(sub["y_true"].sum()),
                    "event_rate": float(sub["y_true"].mean()),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def assign_age_quantile_labels(df: pd.DataFrame, age_col: str, n_age_bins: int) -> pd.DataFrame:
    out = df.copy()
    out["age_bin"] = pd.qcut(out[age_col], q=n_age_bins, duplicates="drop")
    categories = list(out["age_bin"].cat.categories)
    labels = [f"Q{i+1}" for i in range(len(categories))]
    label_map = {cat: label for cat, label in zip(categories, labels)}
    order_map = {label: i + 1 for i, label in enumerate(labels)}
    out["age_bin_label"] = out["age_bin"].map(label_map)
    out["age_bin_label"] = pd.Categorical(out["age_bin_label"], categories=labels, ordered=True)
    out["age_bin_order"] = out["age_bin_label"].map(order_map).astype(int)
    return out


def compute_delta_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    wide = metrics_df.pivot_table(
        index=["endpoint", "group_name", "group_value", "n", "events", "event_rate"],
        columns="model",
        values=["AUROC", "AUPRC", "Brier", "qECE"],
    )
    wide.columns = [f"{metric}_{model}" for metric, model in wide.columns]
    wide = wide.reset_index()
    wide["delta_AUROC_gate_minus_ehr"] = wide["AUROC_GATING_2EXPERT"] - wide["AUROC_LR_EHR"]
    wide["delta_AUPRC_gate_minus_ehr"] = wide["AUPRC_GATING_2EXPERT"] - wide["AUPRC_LR_EHR"]
    wide["delta_Brier_gate_minus_ehr"] = wide["Brier_GATING_2EXPERT"] - wide["Brier_LR_EHR"]
    wide["delta_qECE_gate_minus_ehr"] = wide["qECE_GATING_2EXPERT"] - wide["qECE_LR_EHR"]
    return wide


def plot_wprs_by_sex(sex_summary: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = {"mi_stroke": "#1b9e77", "hf": "#d95f02"}
    x_base = {"Female": 0, "Male": 1}
    offsets = {"mi_stroke": -0.12, "hf": 0.12}
    for endpoint in ["mi_stroke", "hf"]:
        sub = sex_summary[sex_summary["endpoint"] == endpoint]
        for _, row in sub.iterrows():
            x = x_base[row["sex_label"]] + offsets[endpoint]
            ax.errorbar(
                x=x,
                y=row["w_prs_mean"],
                yerr=row["w_prs_sd"],
                fmt="o",
                capsize=4,
                color=colors[endpoint],
                label=endpoint if row["sex_label"] == "Female" else None,
            )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Female", "Male"])
    ax.set_ylabel("Mean w_prs")
    ax.set_title("PRS gate weight by sex")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_wprs_by_age(age_summary: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = {"mi_stroke": "#1b9e77", "hf": "#d95f02"}
    for endpoint in ["mi_stroke", "hf"]:
        sub = age_summary[age_summary["endpoint"] == endpoint].sort_values("age_bin_order")
        ax.plot(sub["age_bin_order"], sub["w_prs_mean"], marker="o", linewidth=2, color=colors[endpoint], label=endpoint)
    ax.set_xlabel("Age quantile bin")
    ax.set_xticks(sorted(age_summary["age_bin_order"].dropna().unique()))
    ax.set_xticklabels(sorted(age_summary["age_bin_label"].dropna().unique()))
    ax.set_ylabel("Mean w_prs")
    ax.set_title("PRS gate weight by age")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_delta_by_sex(delta_df: pd.DataFrame, out_path: Path) -> None:
    sub = delta_df[delta_df["group_name"] == "sex"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    metrics = [
        ("delta_AUROC_gate_minus_ehr", "AUROC delta"),
        ("delta_AUPRC_gate_minus_ehr", "AUPRC delta"),
    ]
    colors = {"mi_stroke": "#1b9e77", "hf": "#d95f02"}
    x_base = {"Female": 0, "Male": 1}
    offsets = {"mi_stroke": -0.12, "hf": 0.12}
    for ax, (metric, title) in zip(axes, metrics):
        for endpoint in ["mi_stroke", "hf"]:
            ss = sub[sub["endpoint"] == endpoint]
            for _, row in ss.iterrows():
                x = x_base[row["group_value"]] + offsets[endpoint]
                ax.bar(x, row[metric], width=0.22, color=colors[endpoint], alpha=0.85, label=endpoint if row["group_value"] == "Female" else None)
        ax.axhline(0.0, color="black", linestyle=":", linewidth=1)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Female", "Male"])
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
    axes[-1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_delta_by_age(delta_df: pd.DataFrame, out_path: Path) -> None:
    sub = delta_df[delta_df["group_name"] == "age_bin"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    metrics = [
        ("delta_AUROC_gate_minus_ehr", "AUROC delta"),
        ("delta_AUPRC_gate_minus_ehr", "AUPRC delta"),
    ]
    colors = {"mi_stroke": "#1b9e77", "hf": "#d95f02"}
    for ax, (metric, title) in zip(axes, metrics):
        for endpoint in ["mi_stroke", "hf"]:
            ss = sub[sub["endpoint"] == endpoint].sort_values("age_bin_order")
            ax.plot(ss["age_bin_order"], ss[metric], marker="o", linewidth=2, color=colors[endpoint], label=endpoint)
        ax.axhline(0.0, color="black", linestyle=":", linewidth=1)
        ax.set_xlabel("Age quantile bin")
        ax.set_xticks(sorted(sub["age_bin_order"].dropna().unique()))
        ax.set_xticklabels(sorted(sub["group_value"].dropna().unique()))
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("GATING - LR_EHR")
    axes[-1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    root = find_project_root(Path.cwd())
    summary_dir = (root / args.summary_dir).resolve()
    summary_dir.mkdir(parents=True, exist_ok=True)

    sex_w_rows = []
    age_w_rows = []
    metrics_frames = []
    endpoint_test_rows = []

    for config_path in args.configs:
        cfg = load_config(config_path)
        endpoint = Path(config_path).stem
        seeds = list(cfg.training.seeds)
        run_paths = RunPaths.from_root(root, cfg.run_name)

        ehr_df = load_ehr(
            cfg.data.ehr_csv,
            id_col=cfg.data.id_col,
            label_col=cfg.data.label_col,
            drop_cols=cfg.data.drop_from_ehr,
        )

        eids_gate, y_gate, p_gate, _, w_gate = build_ensemble(
            preds_dir=run_paths.preds_dir,
            split="test",
            model="GATING_2EXPERT",
            seeds=seeds,
            need_logit=False,
            need_w=True,
            merge_how="inner",
        )
        eids_ehr, y_ehr, p_ehr, _, _ = build_ensemble(
            preds_dir=run_paths.preds_dir,
            split="test",
            model="LR_EHR",
            seeds=seeds,
            need_logit=False,
            need_w=False,
            merge_how="inner",
        )

        df = pd.DataFrame({"eid": eids_gate, "y_true": y_gate, "p_gate": p_gate, "w_prs": w_gate})
        df = df.merge(
            pd.DataFrame({"eid": eids_ehr, "y_true": y_ehr, "p_ehr": p_ehr}),
            on=["eid", "y_true"],
            how="inner",
        )

        df, age_col, sex_col = attach_age_sex(ehr_df, df, eid_col=cfg.data.id_col)
        df["endpoint"] = endpoint
        df["sex_label"] = df[sex_col].map(label_sex)
        df = assign_age_quantile_labels(df, age_col=age_col, n_age_bins=args.n_age_bins)
        endpoint_test_rows.append(df)

        sex_summary = (
            df.groupby([sex_col, "sex_label"], observed=False)["w_prs"]
            .agg(w_prs_mean="mean", w_prs_median="median", w_prs_sd="std", n="count")
            .reset_index()
        )
        sex_summary["endpoint"] = endpoint
        sex_w_rows.append(sex_summary)

        age_summary = (
            df.groupby(["age_bin_label", "age_bin_order"], observed=True)["w_prs"]
            .agg(w_prs_mean="mean", w_prs_median="median", w_prs_sd="std", n="count")
            .reset_index()
        )
        age_summary["endpoint"] = endpoint
        age_w_rows.append(age_summary)

        metrics_frames.append(compute_group_metrics(df, endpoint, "sex", "sex_label", n_bins=cfg.eval.ece_bins))
        age_metrics = compute_group_metrics(df, endpoint, "age_bin", "age_bin_label", n_bins=cfg.eval.ece_bins)
        age_metrics = age_metrics.merge(
            age_summary[["endpoint", "age_bin_label", "age_bin_order"]],
            left_on=["endpoint", "group_value"],
            right_on=["endpoint", "age_bin_label"],
            how="left",
        ).drop(columns=["age_bin_label"])
        metrics_frames.append(age_metrics)

    sex_w_df = pd.concat(sex_w_rows, ignore_index=True)
    age_w_df = pd.concat(age_w_rows, ignore_index=True)
    subgroup_metrics_df = pd.concat(metrics_frames, ignore_index=True)
    subgroup_delta_df = compute_delta_metrics(subgroup_metrics_df)
    age_order_lookup = (
        subgroup_metrics_df[subgroup_metrics_df["group_name"] == "age_bin"][["endpoint", "group_value", "age_bin_order"]]
        .drop_duplicates()
    )
    subgroup_delta_df = subgroup_delta_df.merge(
        age_order_lookup,
        on=["endpoint", "group_value"],
        how="left",
    )

    sex_w_df.to_csv(summary_dir / "w_prs_by_sex.csv", index=False)
    age_w_df.to_csv(summary_dir / "w_prs_by_agebin.csv", index=False)
    subgroup_metrics_df.to_csv(summary_dir / "subgroup_model_metrics.csv", index=False)
    subgroup_delta_df.to_csv(summary_dir / "subgroup_delta_metrics.csv", index=False)
    pd.concat(endpoint_test_rows, ignore_index=True).to_csv(summary_dir / "endpoint_test_with_age_sex.csv", index=False)

    plot_wprs_by_sex(sex_w_df, summary_dir / "w_prs_by_sex_endpoint.png")
    plot_wprs_by_age(age_w_df, summary_dir / "w_prs_by_agebin_endpoint.png")
    plot_delta_by_sex(subgroup_delta_df, summary_dir / "gating_minus_ehr_by_sex.png")
    plot_delta_by_age(subgroup_delta_df, summary_dir / "gating_minus_ehr_by_agebin.png")

    print(f"Saved endpoint sex/age summary outputs to {summary_dir}")


if __name__ == "__main__":
    main()
