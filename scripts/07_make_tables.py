#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from gated_prs.config import load_config
from gated_prs.utils.label_maps import MODEL_DISPLAY_MAP
from gated_prs.utils.paths import RunPaths, find_project_root


PRIMARY_METRICS = ["AUROC", "AUPRC", "Brier", "qECE"]


def parse_args():
    parser = argparse.ArgumentParser(description="Create manuscript-ready summary tables from run outputs.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--run-name", type=str, default=None)
    return parser.parse_args()


def summarize_metrics(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    group_cols = ["model"]
    agg = {}
    for metric in PRIMARY_METRICS:
        agg[f"test_{metric}"] = ["mean", "std"]
    out = df.groupby(group_cols).agg(agg)
    out.columns = [f"{col}_{stat}" for col, stat in out.columns]
    out = out.reset_index()
    out["display_name"] = out["model"].map(MODEL_DISPLAY_MAP).fillna(out["model"])
    return out


def maybe_summarize_seed_file(path: Path, group_cols: list[str]) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    agg = {}
    for metric in PRIMARY_METRICS:
        test_col = f"test_{metric}"
        if test_col in df.columns:
            agg[test_col] = ["mean", "std"]
    if not agg:
        return None
    out = df.groupby(group_cols).agg(agg)
    out.columns = [f"{col}_{stat}" for col, stat in out.columns]
    return out.reset_index()


def main():
    args = parse_args()
    root = find_project_root(Path.cwd())
    cfg = load_config(args.config)
    if args.run_name:
        cfg.run_name = args.run_name

    paths = RunPaths.from_root(root, cfg.run_name)
    tables_dir = paths.run_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    metric_paths = [
        paths.run_dir / "metrics_lr.csv",
        paths.run_dir / "metrics_early_fusion.csv",
        paths.run_dir / "metrics_residual_prs.csv",
        paths.run_dir / "metrics_gating_2expert.csv",
        paths.run_dir / "metrics_mlp_concat.csv",
        paths.run_dir / "metrics_tree.csv",
    ]
    existing = [path for path in metric_paths if path.exists()]
    if not existing:
        raise FileNotFoundError(f"No metrics files found under {paths.run_dir}")

    frames = [pd.read_csv(path) for path in existing]
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(tables_dir / "all_seed_metrics.csv", index=False)

    summary = summarize_metrics(tables_dir / "all_seed_metrics.csv")
    summary.to_csv(tables_dir / "model_comparison.csv", index=False)

    single_prs_summary = maybe_summarize_seed_file(
        paths.run_dir / "metrics_single_prs.csv",
        ["prs_col", "model"],
    )
    if single_prs_summary is not None:
        single_prs_summary.to_csv(tables_dir / "single_prs_summary.csv", index=False)

    tree_summary = maybe_summarize_seed_file(
        paths.run_dir / "metrics_tree.csv",
        ["model", "max_iter", "learning_rate", "max_depth"],
    )
    if tree_summary is not None:
        tree_summary.to_csv(tables_dir / "tree_summary.csv", index=False)

    print("Saved:")
    print(f"- {tables_dir / 'all_seed_metrics.csv'}")
    print(f"- {tables_dir / 'model_comparison.csv'}")
    if single_prs_summary is not None:
        print(f"- {tables_dir / 'single_prs_summary.csv'}")
    if tree_summary is not None:
        print(f"- {tables_dir / 'tree_summary.csv'}")


if __name__ == "__main__":
    main()
