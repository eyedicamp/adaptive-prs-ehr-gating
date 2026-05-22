#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from gated_prs.config import load_config
from gated_prs.data.cohort import align_split
from gated_prs.data.io import load_ehr, load_prs
from gated_prs.data.splits import load_all_splits
from gated_prs.eval.metrics import compute_all
from gated_prs.utils.logging import get_logger
from gated_prs.utils.paths import RunPaths, find_project_root


def parse_args():
    p = argparse.ArgumentParser(description="Tree-based baseline: HistGradientBoosting on EHR+multi-PRS.")
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--max-iter", type=int, default=300)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--max-depth", type=int, default=None)
    return p.parse_args()


def fit_hgb(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    seed: int,
    max_iter: int,
    learning_rate: float,
    max_depth: Optional[int],
) -> HistGradientBoostingClassifier:
    # Use a lightweight gradient boosting tree baseline (no external deps).
    model = HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=seed,
        early_stopping=False,
        class_weight="balanced",
    )
    model.fit(Xtr, ytr)
    return model


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.run_name:
        cfg.run_name = args.run_name
    seeds: List[int] = list(args.seeds) if args.seeds is not None else list(cfg.training.seeds)

    root = find_project_root(Path.cwd())
    paths = RunPaths.from_root(root, cfg.run_name)
    logger = get_logger(log_file=paths.run_dir / "run_tree.log")
    logger.info("Starting HistGradientBoosting baseline on EHR+multi-PRS")

    # load data once
    ehr_df = load_ehr(cfg.data.ehr_csv, id_col=cfg.data.id_col, label_col=cfg.data.label_col, drop_cols=cfg.data.drop_from_ehr)
    prs_df = load_prs(cfg.data.multi_prs_csv, id_col=cfg.data.id_col, prs_cols=cfg.data.prs_cols)

    rows = []
    for seed in tqdm(seeds, desc="seeds"):
        tr, va, te = load_all_splits(cfg.data.splits_dir, seed, id_col=cfg.data.id_col, label_col=cfg.data.label_col)
        dtr = align_split(tr.eids, tr.y, ehr_df, prs_df, cfg.data.id_col, cfg.data.label_col, cfg.data.prs_cols)
        dva = align_split(va.eids, va.y, ehr_df, prs_df, cfg.data.id_col, cfg.data.label_col, cfg.data.prs_cols, ehr_cols=dtr.ehr_cols)
        dte = align_split(te.eids, te.y, ehr_df, prs_df, cfg.data.id_col, cfg.data.label_col, cfg.data.prs_cols, ehr_cols=dtr.ehr_cols)

        Xtr = np.concatenate([dtr.X_ehr, dtr.X_prs], axis=1)
        Xva = np.concatenate([dva.X_ehr, dva.X_prs], axis=1)
        Xte = np.concatenate([dte.X_ehr, dte.X_prs], axis=1)

        model = fit_hgb(
            Xtr,
            dtr.y,
            seed=seed,
            max_iter=args.max_iter,
            learning_rate=args.learning_rate,
            max_depth=args.max_depth,
        )

        p_va = model.predict_proba(Xva)[:, 1]
        p_te = model.predict_proba(Xte)[:, 1]

        rows.append(
            {
                "seed": seed,
                "model": "HGB_EHR_PRS_concat",
                "max_iter": args.max_iter,
                "learning_rate": args.learning_rate,
                "max_depth": args.max_depth,
                **{f"val_{k}": v for k, v in compute_all(dva.y, p_va, n_bins=cfg.eval.ece_bins).items()},
                **{f"test_{k}": v for k, v in compute_all(dte.y, p_te, n_bins=cfg.eval.ece_bins).items()},
                "n_train": len(dtr.y),
                "n_val": len(dva.y),
                "n_test": len(dte.y),
                "pos_rate_train": float(dtr.y.mean()),
                "pos_rate_test": float(dte.y.mean()),
            }
        )

    out = pd.DataFrame(rows)
    out_path = paths.run_dir / "metrics_tree.csv"
    out.to_csv(out_path, index=False)
    logger.info(f"Saved tree baseline metrics to {out_path} with shape {out.shape}")


if __name__ == "__main__":
    main()
