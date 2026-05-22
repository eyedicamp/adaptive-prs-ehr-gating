#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

# local imports without pip install
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from gated_prs.config import load_config
from gated_prs.utils.paths import find_project_root, RunPaths
from gated_prs.eval.ensemble import build_ensemble, calibrate_per_seed_then_ensemble_test
from gated_prs.eval.metrics import compute_all, brier_score, ece_quantile
from gated_prs.eval.bootstrap import paired_bootstrap_diff, bootstrap_diff_scalar
from gated_prs.eval.topk import topk_delta_table
from gated_prs.eval.plots import plot_calibration, plot_pred_hist


def parse_args():
    parser = argparse.ArgumentParser(description="Ensemble, calibration, bootstrap comparison.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to config YAML.")
    parser.add_argument("--run-name", type=str, default=None, help="Override run_name in config.")
    parser.add_argument("--cal-method", type=str, default="isotonic", choices=["isotonic", "platt", "temp"], help="Calibration method.")
    parser.add_argument("--model-a", type=str, default="LR_EHR_PRS_concat", help="Baseline model name.")
    parser.add_argument("--model-b", type=str, default="GATING_2EXPERT", help="Comparison model name.")
    parser.add_argument("--merge-how", type=str, default="inner", choices=["inner", "outer"], help="Merge strategy for ensembles across seeds.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override seeds (default: config.training.seeds).")
    parser.add_argument("--n-bootstrap", type=int, default=None, help="Override n_bootstrap (default: config.eval.n_bootstrap).")
    parser.add_argument("--plot-xmax", type=float, default=1.0, help="Main calibration plot x-axis max.")
    parser.add_argument("--plot-ymax", type=float, default=1.0, help="Main calibration plot y-axis max.")
    parser.add_argument("--plot-inset", action="store_true", help="If set, show 0~1 inset when main axis is zoomed.")
    return parser.parse_args()


def _align_models(eid_a, y_a, p_a, eid_b, y_b, p_b):
    df_a = pd.DataFrame({"eid": eid_a, "y_true": y_a, "p_a": p_a})
    df_b = pd.DataFrame({"eid": eid_b, "y_true": y_b, "p_b": p_b})
    df = df_a.merge(df_b, on=["eid", "y_true"], how="inner").sort_values("eid").reset_index(drop=True)
    return df["eid"].to_numpy(int), df["y_true"].to_numpy(int), df["p_a"].to_numpy(float), df["p_b"].to_numpy(float)


def main():
    args = parse_args()
    root = find_project_root(Path.cwd())
    cfg = load_config(args.config)
    if args.run_name:
        cfg.run_name = args.run_name

    seeds = list(args.seeds) if args.seeds is not None else list(cfg.training.seeds)
    paths = RunPaths.from_root(root, cfg.run_name)

    # override n_bootstrap if provided
    n_boot = args.n_bootstrap if args.n_bootstrap is not None else cfg.eval.n_bootstrap

    # RAW ensemble (test)
    eid_a_raw, y_a_raw, p_a_raw, _, _ = build_ensemble(
        preds_dir=paths.preds_dir, split="test", model=args.model_a, seeds=seeds,
        need_logit=False, merge_how=args.merge_how
    )
    eid_b_raw, y_b_raw, p_b_raw, _, _ = build_ensemble(
        preds_dir=paths.preds_dir, split="test", model=args.model_b, seeds=seeds,
        need_logit=False, merge_how=args.merge_how
    )
    eid_test_raw, y_test_raw, p_a_raw, p_b_raw = _align_models(
        eid_a_raw, y_a_raw, p_a_raw,
        eid_b_raw, y_b_raw, p_b_raw,
    )
    df_raw = pd.DataFrame(
        {
            "eid": eid_test_raw,
            "y_true": y_test_raw,
            "p_a_raw": p_a_raw,
            "p_b_raw": p_b_raw,
        }
    )

    # Calibration per seed -> ensemble (test)
    eid_a_cal, y_a_cal, p_a_cal, df_a_cal = calibrate_per_seed_then_ensemble_test(
        preds_dir=paths.preds_dir, model=args.model_a, seeds=seeds,
        method=args.cal_method, calibrated_tag=args.cal_method, merge_how=args.merge_how
    )
    eid_b_cal, y_b_cal, p_b_cal, df_b_cal = calibrate_per_seed_then_ensemble_test(
        preds_dir=paths.preds_dir, model=args.model_b, seeds=seeds,
        method=args.cal_method, calibrated_tag=args.cal_method, merge_how=args.merge_how
    )
    # align calibrated to same cohort as raw
    df_cal = (
        pd.DataFrame({"eid": eid_a_cal, "y_true": y_a_cal, "p_a_cal": p_a_cal})
        .merge(pd.DataFrame({"eid": eid_b_cal, "y_true": y_b_cal, "p_b_cal": p_b_cal}),
               on=["eid", "y_true"], how="inner")
        .merge(df_raw[["eid", "y_true"]], on=["eid", "y_true"], how="inner")
        .sort_values("eid")
        .reset_index(drop=True)
    )

    # Final, strict alignment on identical cohort/order for raw and calibrated probs.
    df_all = (
        df_cal
        .merge(df_raw, on=["eid", "y_true"], how="inner")
        .sort_values("eid")
        .reset_index(drop=True)
    )
    eid_test = df_all["eid"].to_numpy(int)
    y_test = df_all["y_true"].to_numpy(int)
    p_a_raw = df_all["p_a_raw"].to_numpy(float)
    p_b_raw = df_all["p_b_raw"].to_numpy(float)
    p_a_cal = df_all["p_a_cal"].to_numpy(float)
    p_b_cal = df_all["p_b_cal"].to_numpy(float)

    # Quick diagnostics for calibration-plot interpretation.
    print(
        f"[Cohort] N={len(df_all)} pos_rate={y_test.mean():.5f} "
        f"rawA<=0.2={np.mean(p_a_raw <= 0.2):.3f} rawB<=0.2={np.mean(p_b_raw <= 0.2):.3f}"
    )

    # Metrics table
    rows = [
        {"model": f"{args.model_a}_raw", **compute_all(y_test, p_a_raw, n_bins=cfg.eval.ece_bins)},
        {"model": f"{args.model_a}_{args.cal_method}", **compute_all(y_test, p_a_cal, n_bins=cfg.eval.ece_bins)},
        {"model": f"{args.model_b}_raw", **compute_all(y_test, p_b_raw, n_bins=cfg.eval.ece_bins)},
        {"model": f"{args.model_b}_{args.cal_method}", **compute_all(y_test, p_b_cal, n_bins=cfg.eval.ece_bins)},
    ]
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(paths.run_dir / "ensemble_metrics.csv", index=False)

    # Bootstrap deltas (B-A)
    res_auc_raw = paired_bootstrap_diff(y_test, p_a_raw, p_b_raw, metric_fn=lambda yy, pp: compute_all(yy, pp, n_bins=1)["AUROC"],
                                        n_boot=n_boot, seed=0, show_progress=False)
    res_prc_raw = paired_bootstrap_diff(y_test, p_a_raw, p_b_raw, metric_fn=lambda yy, pp: compute_all(yy, pp, n_bins=1)["AUPRC"],
                                        n_boot=n_boot, seed=0, show_progress=False)
    res_auc_cal = paired_bootstrap_diff(y_test, p_a_cal, p_b_cal, metric_fn=lambda yy, pp: compute_all(yy, pp, n_bins=1)["AUROC"],
                                        n_boot=n_boot, seed=0, show_progress=False)
    res_prc_cal = paired_bootstrap_diff(y_test, p_a_cal, p_b_cal, metric_fn=lambda yy, pp: compute_all(yy, pp, n_bins=1)["AUPRC"],
                                        n_boot=n_boot, seed=0, show_progress=False)

    # Calibration improvements per model (after-before)
    res_cal = []
    for name, p_before, p_after in [
        (args.model_a, p_a_raw, p_a_cal),
        (args.model_b, p_b_raw, p_b_cal),
    ]:
        diff_brier = bootstrap_diff_scalar(y_test, p_before, p_after, brier_score, n_boot=n_boot, seed=0, show_progress=False)
        diff_qece = bootstrap_diff_scalar(
            y_test, p_before, p_after,
            lambda yy, pp: ece_quantile(yy, pp, n_bins=cfg.eval.ece_bins)[0],
            n_boot=n_boot, seed=0, show_progress=False,
        )
        res_cal.append({"model": name, "metric": "Brier", **diff_brier})
        res_cal.append({"model": name, "metric": f"qECE({cfg.eval.ece_bins})", **diff_qece})

    boot_df = pd.DataFrame([
        {"name": "dAUROC(B-A)_raw", **res_auc_raw},
        {"name": "dAUPRC(B-A)_raw", **res_prc_raw},
        {"name": f"dAUROC(B-A)_{args.cal_method}", **res_auc_cal},
        {"name": f"dAUPRC(B-A)_{args.cal_method}", **res_prc_cal},
    ])
    boot_df.to_csv(paths.run_dir / "bootstrap_discrimination.csv", index=False)
    pd.DataFrame(res_cal).to_csv(paths.run_dir / "bootstrap_calibration.csv", index=False)

    # Top-k delta tables
    tbl_raw = topk_delta_table(y_test, p_a_raw, p_b_raw, cfg.eval.topk_percents, nameA=args.model_a, nameB=args.model_b, tag="RAW")
    tbl_cal = topk_delta_table(y_test, p_a_cal, p_b_cal, cfg.eval.topk_percents, nameA=args.model_a, nameB=args.model_b, tag=f"CAL({args.cal_method})")
    tbl = pd.concat([tbl_raw, tbl_cal], ignore_index=True)
    tbl.to_csv(paths.run_dir / "topk_delta.csv", index=False)

    # Plots
    title_a = (
        "Calibration curve (LR (EHR + PRS concat), isotonic)"
        if args.model_a == "LR_EHR_PRS_concat" and args.cal_method == "isotonic"
        else f"{args.model_a} calibration ({args.cal_method})"
    )
    title_b = (
        "Calibration curve (Two-expert gating, isotonic)"
        if args.model_b == "GATING_2EXPERT" and args.cal_method == "isotonic"
        else f"{args.model_b} calibration ({args.cal_method})"
    )

    plot_calibration(
        y_test,
        {f"{args.model_a}_raw": p_a_raw, f"{args.model_a}_{args.cal_method}": p_a_cal},
        n_bins=cfg.eval.ece_bins,
        title=title_a,
        xlim=(0.0, float(args.plot_xmax)),
        ylim=(0.0, float(args.plot_ymax)),
        add_inset=bool(args.plot_inset),
        save_path=paths.calib_dir / f"{args.model_a}_calibration_{args.cal_method}.png",
    )
    plot_calibration(
        y_test,
        {f"{args.model_b}_raw": p_b_raw, f"{args.model_b}_{args.cal_method}": p_b_cal},
        n_bins=cfg.eval.ece_bins,
        title=title_b,
        xlim=(0.0, float(args.plot_xmax)),
        ylim=(0.0, float(args.plot_ymax)),
        add_inset=bool(args.plot_inset),
        save_path=paths.calib_dir / f"{args.model_b}_calibration_{args.cal_method}.png",
    )
    plot_pred_hist(
        {f"{args.model_a}_raw": p_a_raw, f"{args.model_a}_{args.cal_method}": p_a_cal},
        save_path=paths.calib_dir / f"hist_{args.model_a}_{args.cal_method}.png",
    )
    plot_pred_hist(
        {f"{args.model_b}_raw": p_b_raw, f"{args.model_b}_{args.cal_method}": p_b_cal},
        save_path=paths.calib_dir / f"hist_{args.model_b}_{args.cal_method}.png",
    )

    print("Saved:")
    print(f"- Metrics: {paths.run_dir / 'ensemble_metrics.csv'}")
    print(f"- Bootstrap: {paths.run_dir / 'bootstrap_discrimination.csv'}, {paths.run_dir / 'bootstrap_calibration.csv'}")
    print(f"- Top-k delta: {paths.run_dir / 'topk_delta.csv'}")
    print(f"- Calibration plots: {paths.calib_dir}")


if __name__ == "__main__":
    main()
