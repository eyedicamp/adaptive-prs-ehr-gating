#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from gated_prs.config import load_config
from gated_prs.eval.ensemble import build_ensemble
from gated_prs.utils.paths import RunPaths, find_project_root


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quantify PRS-driven risk refinement within EHR-risk strata."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to config YAML.")
    parser.add_argument("--run-name", type=str, default=None, help="Optional run-name override.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Seeds to ensemble.")
    parser.add_argument("--merge-how", type=str, default="inner", choices=["inner", "outer"], help="Merge strategy across seeds.")
    parser.add_argument("--n-deciles", type=int, default=10, help="Number of LR_EHR risk bins.")
    parser.add_argument("--n-within-bins", type=int, default=3, help="Number of within-decile bins for PRS/gating features.")
    return parser.parse_args()


def qbin_from_rank(values: pd.Series, n_bins: int, labels: List[str]) -> pd.Series:
    ranked = values.rank(method="first", pct=True)
    eps = np.finfo(float).eps
    clipped = ranked.clip(eps, 1.0 - eps)
    return pd.qcut(clipped, q=n_bins, labels=labels)


def add_within_decile_bins(df: pd.DataFrame, value_col: str, out_col: str, n_bins: int = 3) -> pd.DataFrame:
    label_map = {
        3: ["low", "mid", "high"],
        4: ["q1", "q2", "q3", "q4"],
        5: ["q1", "q2", "q3", "q4", "q5"],
    }
    labels = label_map.get(n_bins, [f"bin{i+1}" for i in range(n_bins)])
    out = df.copy()
    out[out_col] = (
        out.groupby("ehr_decile", group_keys=False)[value_col]
        .apply(lambda s: qbin_from_rank(s, n_bins=n_bins, labels=labels))
        .astype(str)
    )
    return out


def summarize_by_group(df: pd.DataFrame, stratifier: str, group_col: str) -> pd.DataFrame:
    grp = df.groupby(["ehr_decile", group_col], observed=False)
    summary = (
        grp.agg(
            n=("y_true", "size"),
            events=("y_true", "sum"),
            event_rate=("y_true", "mean"),
            mean_p_ehr=("p_ehr", "mean"),
            mean_p_concat=("p_concat", "mean"),
            mean_p_gate=("p_gate", "mean"),
            mean_w_prs=("w_prs", "mean"),
            mean_uplift_concat=("uplift_concat", "mean"),
            mean_uplift_gate=("uplift_gate", "mean"),
        )
        .reset_index()
        .rename(columns={group_col: "group_value"})
    )
    summary["stratifier"] = stratifier

    decile_base = (
        df.groupby("ehr_decile", observed=False)
        .agg(
            decile_n=("y_true", "size"),
            decile_events=("y_true", "sum"),
            decile_event_rate=("y_true", "mean"),
        )
        .reset_index()
    )
    summary = summary.merge(decile_base, on="ehr_decile", how="left")
    summary["event_rate_diff_vs_decile"] = summary["event_rate"] - summary["decile_event_rate"]
    summary["event_rate_ratio_vs_decile"] = summary["event_rate"] / summary["decile_event_rate"].clip(lower=1e-9)
    return summary


def summarize_direction(df: pd.DataFrame, uplift_col: str, stratifier: str) -> pd.DataFrame:
    out = df.copy()
    out["direction"] = np.where(out[uplift_col] > 0, "up", np.where(out[uplift_col] < 0, "down", "flat"))
    grp = (
        out.groupby(["ehr_decile", "direction"], observed=False)
        .agg(
            n=("y_true", "size"),
            events=("y_true", "sum"),
            event_rate=("y_true", "mean"),
            mean_uplift=(uplift_col, "mean"),
        )
        .reset_index()
    )
    grp["stratifier"] = stratifier
    return grp


def high_low_gap(summary_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (stratifier, decile), sub in summary_df.groupby(["stratifier", "ehr_decile"], observed=False):
        high = sub[sub["group_value"] == "high"]
        low = sub[sub["group_value"] == "low"]
        if high.empty or low.empty:
            continue
        rows.append(
            {
                "stratifier": stratifier,
                "ehr_decile": decile,
                "event_rate_high": float(high["event_rate"].iloc[0]),
                "event_rate_low": float(low["event_rate"].iloc[0]),
                "event_rate_gap": float(high["event_rate"].iloc[0] - low["event_rate"].iloc[0]),
                "lift_ratio_high_vs_low": float(
                    high["event_rate"].iloc[0] / max(low["event_rate"].iloc[0], 1e-9)
                ),
                "mean_p_gate_high": float(high["mean_p_gate"].iloc[0]),
                "mean_p_gate_low": float(low["mean_p_gate"].iloc[0]),
                "mean_p_concat_high": float(high["mean_p_concat"].iloc[0]),
                "mean_p_concat_low": float(low["mean_p_concat"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def plot_event_rate_by_decile(summary_df: pd.DataFrame, out_path: Path) -> None:
    stratifiers = ["w_prs", "uplift_gate", "uplift_concat"]
    fig, axes = plt.subplots(1, len(stratifiers), figsize=(16, 4), sharey=True)
    colors = {"low": "#4c78a8", "mid": "#9ecae9", "high": "#d62728"}
    for ax, stratifier in zip(axes, stratifiers):
        sub = summary_df[summary_df["stratifier"] == stratifier].copy()
        for label in ["low", "mid", "high"]:
            curve = sub[sub["group_value"] == label].sort_values("ehr_decile")
            if curve.empty:
                continue
            ax.plot(
                curve["ehr_decile"],
                curve["event_rate"],
                marker="o",
                linewidth=2,
                color=colors[label],
                label=label,
            )
        ax.set_title(stratifier)
        ax.set_xlabel("LR_EHR decile")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Observed event rate")
    axes[-1].legend(frameon=False, title="Within-decile group")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_high_low_gap(gap_df: pd.DataFrame, out_path: Path) -> None:
    stratifiers = ["w_prs", "uplift_gate", "uplift_concat"]
    fig, axes = plt.subplots(1, len(stratifiers), figsize=(16, 4), sharey=True)
    for ax, stratifier in zip(axes, stratifiers):
        sub = gap_df[gap_df["stratifier"] == stratifier].sort_values("ehr_decile")
        ax.bar(sub["ehr_decile"], sub["event_rate_gap"], color="#d62728", alpha=0.85)
        ax.axhline(0.0, color="black", linestyle=":", linewidth=1)
        ax.set_title(f"{stratifier}: high - low")
        ax.set_xlabel("LR_EHR decile")
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("Observed event-rate gap")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_direction_rates(direction_df: pd.DataFrame, out_path: Path) -> None:
    stratifiers = ["uplift_gate", "uplift_concat"]
    fig, axes = plt.subplots(1, len(stratifiers), figsize=(12, 4), sharey=True)
    colors = {"down": "#4c78a8", "flat": "#9e9e9e", "up": "#d62728"}
    for ax, stratifier in zip(axes, stratifiers):
        sub = direction_df[direction_df["stratifier"] == stratifier]
        for direction in ["down", "flat", "up"]:
            curve = sub[sub["direction"] == direction].sort_values("ehr_decile")
            if curve.empty:
                continue
            ax.plot(
                curve["ehr_decile"],
                curve["event_rate"],
                marker="o",
                linewidth=2,
                color=colors[direction],
                label=direction,
            )
        ax.set_title(stratifier)
        ax.set_xlabel("LR_EHR decile")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Observed event rate")
    axes[-1].legend(frameon=False, title="Reclassification")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    root = find_project_root(Path.cwd())
    cfg = load_config(args.config)
    if args.run_name:
        cfg.run_name = args.run_name
    seeds = list(args.seeds) if args.seeds is not None else list(cfg.training.seeds)
    run_paths = RunPaths.from_root(root, cfg.run_name)

    eids_ehr, y_ehr, p_ehr, _, _ = build_ensemble(
        preds_dir=run_paths.preds_dir,
        split="test",
        model="LR_EHR",
        seeds=seeds,
        need_logit=False,
        merge_how=args.merge_how,
    )
    eids_concat, y_concat, p_concat, _, _ = build_ensemble(
        preds_dir=run_paths.preds_dir,
        split="test",
        model="LR_EHR_PRS_concat",
        seeds=seeds,
        need_logit=False,
        merge_how=args.merge_how,
    )
    eids_gate, y_gate, p_gate, _, w_prs = build_ensemble(
        preds_dir=run_paths.preds_dir,
        split="test",
        model="GATING_2EXPERT",
        seeds=seeds,
        need_logit=False,
        need_w=True,
        merge_how=args.merge_how,
    )

    df = (
        pd.DataFrame({"eid": eids_ehr, "y_true": y_ehr, "p_ehr": p_ehr})
        .merge(pd.DataFrame({"eid": eids_concat, "y_true": y_concat, "p_concat": p_concat}), on=["eid", "y_true"], how="inner")
        .merge(pd.DataFrame({"eid": eids_gate, "y_true": y_gate, "p_gate": p_gate, "w_prs": w_prs}), on=["eid", "y_true"], how="inner")
        .sort_values("eid")
        .reset_index(drop=True)
    )

    df["uplift_gate"] = df["p_gate"] - df["p_ehr"]
    df["uplift_concat"] = df["p_concat"] - df["p_ehr"]
    df["ehr_decile"] = (
        qbin_from_rank(
            df["p_ehr"],
            n_bins=args.n_deciles,
            labels=[f"D{i}" for i in range(1, args.n_deciles + 1)],
        )
        .astype(str)
    )

    df = add_within_decile_bins(df, "w_prs", "w_prs_group", n_bins=args.n_within_bins)
    df = add_within_decile_bins(df, "uplift_gate", "uplift_gate_group", n_bins=args.n_within_bins)
    df = add_within_decile_bins(df, "uplift_concat", "uplift_concat_group", n_bins=args.n_within_bins)

    decile_summary = (
        df.groupby("ehr_decile", observed=False)
        .agg(
            n=("y_true", "size"),
            events=("y_true", "sum"),
            event_rate=("y_true", "mean"),
            mean_p_ehr=("p_ehr", "mean"),
            mean_p_concat=("p_concat", "mean"),
            mean_p_gate=("p_gate", "mean"),
            mean_w_prs=("w_prs", "mean"),
            mean_uplift_gate=("uplift_gate", "mean"),
            mean_uplift_concat=("uplift_concat", "mean"),
        )
        .reset_index()
    )

    refinement_frames = [
        summarize_by_group(df, "w_prs", "w_prs_group"),
        summarize_by_group(df, "uplift_gate", "uplift_gate_group"),
        summarize_by_group(df, "uplift_concat", "uplift_concat_group"),
    ]
    refinement_summary = pd.concat(refinement_frames, ignore_index=True)
    high_low_summary = high_low_gap(refinement_summary)
    direction_summary = pd.concat(
        [
            summarize_direction(df, "uplift_gate", "uplift_gate"),
            summarize_direction(df, "uplift_concat", "uplift_concat"),
        ],
        ignore_index=True,
    )

    overall_reclass = []
    for stratifier, uplift_col in [("uplift_gate", "uplift_gate"), ("uplift_concat", "uplift_concat")]:
        overall_reclass.append(
            {
                "stratifier": stratifier,
                "n_up": int((df[uplift_col] > 0).sum()),
                "n_down": int((df[uplift_col] < 0).sum()),
                "pct_up": float((df[uplift_col] > 0).mean()),
                "pct_down": float((df[uplift_col] < 0).mean()),
                "event_rate_up": float(df.loc[df[uplift_col] > 0, "y_true"].mean()),
                "event_rate_down": float(df.loc[df[uplift_col] < 0, "y_true"].mean()),
            }
        )
    overall_reclass_df = pd.DataFrame(overall_reclass)

    out_dir = run_paths.run_dir / "risk_refinement"
    out_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(out_dir / "test_ensemble_with_refinement_features.csv", index=False)
    decile_summary.to_csv(out_dir / "ehr_decile_summary.csv", index=False)
    refinement_summary.to_csv(out_dir / "within_decile_refinement_summary.csv", index=False)
    high_low_summary.to_csv(out_dir / "within_decile_high_low_gap.csv", index=False)
    direction_summary.to_csv(out_dir / "reclassification_direction_by_decile.csv", index=False)
    overall_reclass_df.to_csv(out_dir / "reclassification_direction_overall.csv", index=False)

    plot_event_rate_by_decile(refinement_summary, out_dir / "event_rate_by_decile_and_refinement.png")
    plot_high_low_gap(high_low_summary, out_dir / "high_low_event_rate_gap_by_decile.png")
    plot_direction_rates(direction_summary, out_dir / "reclassification_direction_event_rate.png")

    print(f"Saved risk refinement outputs to {out_dir}")


if __name__ == "__main__":
    main()
