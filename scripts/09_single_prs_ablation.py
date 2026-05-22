#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from gated_prs.config import load_config
from gated_prs.utils.paths import find_project_root, RunPaths
from gated_prs.utils.logging import get_logger
from gated_prs.data.io import load_ehr, load_prs
from gated_prs.data.splits import load_all_splits
from gated_prs.data.cohort import align_split
from gated_prs.models.baselines import fit_lr, predict_lr
from gated_prs.eval.metrics import compute_all


def parse_args():
    p = argparse.ArgumentParser(description="Train LR_EHR + single PRS per PRS column.")
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--prs-cols", type=str, nargs="+", default=None, help="PRS columns to test (default: config.data.prs_cols)")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.run_name:
        cfg.run_name = args.run_name
    seeds = list(args.seeds) if args.seeds is not None else list(cfg.training.seeds)
    prs_cols = args.prs_cols if args.prs_cols is not None else cfg.data.prs_cols

    root = find_project_root(Path.cwd())
    paths = RunPaths.from_root(root, cfg.run_name)
    logger = get_logger(log_file=paths.run_dir / "run_single_prs.log")

    # load data once
    ehr_df = load_ehr(cfg.data.ehr_csv, id_col=cfg.data.id_col, label_col=cfg.data.label_col, drop_cols=cfg.data.drop_from_ehr)
    prs_df_full = pd.read_csv(cfg.data.multi_prs_csv)

    rows = []
    for prs_col in prs_cols:
        logger.info(f"Running single PRS column: {prs_col}")
        prs_df = prs_df_full[[cfg.data.id_col, prs_col]].copy()
        for seed in tqdm(seeds, desc=f"{prs_col} (seeds)"):
            tr, va, te = load_all_splits(cfg.data.splits_dir, seed, id_col=cfg.data.id_col, label_col=cfg.data.label_col)
            dtr = align_split(tr.eids, tr.y, ehr_df, prs_df, cfg.data.id_col, cfg.data.label_col, [prs_col])
            dva = align_split(va.eids, va.y, ehr_df, prs_df, cfg.data.id_col, cfg.data.label_col, [prs_col], ehr_cols=dtr.ehr_cols)
            dte = align_split(te.eids, te.y, ehr_df, prs_df, cfg.data.id_col, cfg.data.label_col, [prs_col], ehr_cols=dtr.ehr_cols)

            # concat EHR + single PRS
            Xtr = np.concatenate([dtr.X_ehr, dtr.X_prs], axis=1)
            Xva = np.concatenate([dva.X_ehr, dva.X_prs], axis=1)
            Xte = np.concatenate([dte.X_ehr, dte.X_prs], axis=1)

            m = fit_lr(Xtr, dtr.y, seed=seed, **{})
            p_va, _ = predict_lr(m, Xva)
            p_te, _ = predict_lr(m, Xte)

            rows.append({
                "prs_col": prs_col,
                "seed": seed,
                "model": f"LR_EHR_plus_{prs_col}",
                **{f"val_{k}": v for k, v in compute_all(dva.y, p_va, n_bins=cfg.eval.ece_bins).items()},
                **{f"test_{k}": v for k, v in compute_all(dte.y, p_te, n_bins=cfg.eval.ece_bins).items()},
                "n_train": len(dtr.y),
                "n_val": len(dva.y),
                "n_test": len(dte.y),
                "pos_rate_train": float(dtr.y.mean()),
                "pos_rate_test": float(dte.y.mean()),
            })

    out = pd.DataFrame(rows)
    out.to_csv(paths.run_dir / "metrics_single_prs.csv", index=False)
    logger.info(f"Saved metrics_single_prs.csv with shape {out.shape}")


if __name__ == "__main__":
    main()
