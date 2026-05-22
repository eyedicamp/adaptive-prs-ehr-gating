#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from gated_prs.config import load_config
from gated_prs.eval.decision import dca_table
from gated_prs.eval.ensemble import (
    build_calibrated_test_ensemble,
    build_ensemble,
    calibrate_per_seed_then_ensemble_test,
)
from gated_prs.eval.metrics import compute_all, brier_score
from gated_prs.utils.paths import RunPaths, find_project_root


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare raw vs calibrated ensemble metrics across multiple calibrators."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to config YAML.")
    parser.add_argument("--run-name", type=str, default=None, help="Override run_name in config.")
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["LR_EHR_PRS_concat", "GATING_2EXPERT"],
        help="Model names to summarize.",
    )
    parser.add_argument(
        "--cal-methods",
        type=str,
        nargs="+",
        default=["isotonic", "platt", "temp"],
        choices=["isotonic", "platt", "temp"],
        help="Calibration methods to compare against raw ensemble predictions.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override seeds.")
    parser.add_argument(
        "--merge-how",
        type=str,
        default="inner",
        choices=["inner", "outer"],
        help="Merge strategy across seeds.",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=None,
        help="Decision thresholds. Default: 0.01~0.20 step 0.01.",
    )
    parser.add_argument(
        "--force-recalibrate",
        action="store_true",
        help="Ignore existing calibrated test CSVs and refit calibrators.",
    )
    return parser.parse_args()


def prevalence_brier_reference(y: np.ndarray) -> float:
    prevalence = float(np.mean(y.astype(float)))
    return float(np.mean((prevalence - y.astype(float)) ** 2))


def align_on_common_eids(raw_triplet: Tuple[np.ndarray, np.ndarray, np.ndarray], cal_triplet: Tuple[np.ndarray, np.ndarray, np.ndarray]):
    eid_raw, y_raw, p_raw = raw_triplet
    eid_cal, y_cal, p_cal = cal_triplet
    df = (
        pd.DataFrame({"eid": eid_raw, "y_true": y_raw, "p_raw": p_raw})
        .merge(
            pd.DataFrame({"eid": eid_cal, "y_true": y_cal, "p_cal": p_cal}),
            on=["eid", "y_true"],
            how="inner",
        )
        .sort_values("eid")
        .reset_index(drop=True)
    )
    return (
        df["eid"].to_numpy(int),
        df["y_true"].to_numpy(int),
        df["p_raw"].to_numpy(float),
        df["p_cal"].to_numpy(float),
    )


def main():
    args = parse_args()
    root = find_project_root(Path.cwd())
    cfg = load_config(args.config)
    if args.run_name:
        cfg.run_name = args.run_name

    seeds = list(args.seeds) if args.seeds is not None else list(cfg.training.seeds)
    thresholds = args.thresholds if args.thresholds is not None else [x / 100.0 for x in range(1, 21)]

    paths = RunPaths.from_root(root, cfg.run_name)
    tables_dir = paths.run_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    metrics_rows: List[Dict[str, float]] = []
    brier_rows: List[Dict[str, float]] = []
    dca_rows: List[Dict[str, float]] = []

    for model in args.models:
        eid_raw, y_raw, p_raw, _, _ = build_ensemble(
            preds_dir=paths.preds_dir,
            split="test",
            model=model,
            seeds=seeds,
            need_logit=False,
            merge_how=args.merge_how,
        )
        raw_metrics = compute_all(y_raw, p_raw, n_bins=cfg.eval.ece_bins)
        metrics_rows.append(
            {
                "model": model,
                "calibrator": "raw",
                **raw_metrics,
                "n": int(len(y_raw)),
            }
        )

        brier_ref = prevalence_brier_reference(y_raw)
        raw_brier = brier_score(y_raw, p_raw)
        brier_rows.append(
            {
                "model": model,
                "calibrator": "raw",
                "brier": raw_brier,
                "brier_ref": brier_ref,
                "brier_skill_score": 1.0 - (raw_brier / brier_ref),
            }
        )

        dca_raw = dca_table(y_raw, p_raw, thresholds)
        dca_raw.insert(0, "calibrator", "raw")
        dca_raw.insert(0, "model", model)
        dca_rows.extend(dca_raw.to_dict(orient="records"))

        for method in args.cal_methods:
            if args.force_recalibrate:
                eid_cal, y_cal, p_cal, _ = calibrate_per_seed_then_ensemble_test(
                    preds_dir=paths.preds_dir,
                    model=model,
                    seeds=seeds,
                    method=method,
                    calibrated_tag=method,
                    merge_how=args.merge_how,
                    save_calibrated_test=True,
                )
            else:
                try:
                    eid_cal, y_cal, p_cal, _ = build_calibrated_test_ensemble(
                        preds_dir=paths.preds_dir,
                        model=model,
                        seeds=seeds,
                        calibrated_tag=method,
                        merge_how=args.merge_how,
                    )
                except FileNotFoundError:
                    eid_cal, y_cal, p_cal, _ = calibrate_per_seed_then_ensemble_test(
                        preds_dir=paths.preds_dir,
                        model=model,
                        seeds=seeds,
                        method=method,
                        calibrated_tag=method,
                        merge_how=args.merge_how,
                        save_calibrated_test=True,
                    )
            _, y_common, p_raw_common, p_cal_common = align_on_common_eids(
                (eid_raw, y_raw, p_raw),
                (eid_cal, y_cal, p_cal),
            )

            cal_metrics = compute_all(y_common, p_cal_common, n_bins=cfg.eval.ece_bins)
            metrics_rows.append(
                {
                    "model": model,
                    "calibrator": method,
                    **cal_metrics,
                    "n": int(len(y_common)),
                }
            )

            cal_brier = brier_score(y_common, p_cal_common)
            cal_brier_ref = prevalence_brier_reference(y_common)
            brier_rows.append(
                {
                    "model": model,
                    "calibrator": method,
                    "brier": cal_brier,
                    "brier_ref": cal_brier_ref,
                    "brier_skill_score": 1.0 - (cal_brier / cal_brier_ref),
                }
            )

            dca_cal = dca_table(y_common, p_cal_common, thresholds)
            dca_cal.insert(0, "calibrator", method)
            dca_cal.insert(0, "model", model)
            dca_rows.extend(dca_cal.to_dict(orient="records"))

    metrics_df = pd.DataFrame(metrics_rows)
    brier_df = pd.DataFrame(brier_rows)
    dca_df = pd.DataFrame(dca_rows)

    metrics_path = tables_dir / "ensemble_metrics_by_calibrator.csv"
    brier_path = tables_dir / "brier_skill_score.csv"
    dca_path = tables_dir / "dca_raw_vs_calibrated.csv"

    metrics_df.to_csv(metrics_path, index=False)
    brier_df.to_csv(brier_path, index=False)
    dca_df.to_csv(dca_path, index=False)

    print("Saved:")
    print(f"- {metrics_path}")
    print(f"- {brier_path}")
    print(f"- {dca_path}")


if __name__ == "__main__":
    main()
