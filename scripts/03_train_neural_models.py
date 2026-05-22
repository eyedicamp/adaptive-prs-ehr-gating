#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import pandas as pd
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from gated_prs.config import load_config
from gated_prs.data.io import load_ehr, load_prs
from gated_prs.train.runner import run_seed_torch
from gated_prs.utils.logging import get_logger
from gated_prs.utils.paths import RunPaths, find_project_root


def parse_args():
    parser = argparse.ArgumentParser(description="Train neural multimodal models.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument(
        "--torch-models",
        type=str,
        nargs="+",
        default=["EARLY_FUSION", "RESIDUAL_PRS", "GATING_2EXPERT"],
    )
    return parser.parse_args()


def main():
    args = parse_args()
    root = find_project_root(Path.cwd())
    cfg = load_config(args.config)
    if args.run_name:
        cfg.run_name = args.run_name
    seeds: List[int] = list(args.seeds) if args.seeds is not None else list(cfg.training.seeds)

    paths = RunPaths.from_root(root, cfg.run_name)
    logger = get_logger(log_file=paths.run_dir / "run_neural_models.log")

    ehr_df = load_ehr(
        cfg.data.ehr_csv,
        id_col=cfg.data.id_col,
        label_col=cfg.data.label_col,
        drop_cols=cfg.data.drop_from_ehr,
    )
    prs_df = load_prs(cfg.data.multi_prs_csv, id_col=cfg.data.id_col, prs_cols=cfg.data.prs_cols)

    for model_name in [m.upper() for m in args.torch_models]:
        rows = []
        for seed in tqdm(seeds, desc=model_name):
            rows.append(
                run_seed_torch(
                    cfg,
                    ehr_df,
                    prs_df,
                    seed=seed,
                    model_name=model_name,
                    paths=paths,
                    logger=logger,
                )
            )
        metrics = pd.concat(rows, ignore_index=True)
        out_path = paths.run_dir / f"metrics_{model_name.lower()}.csv"
        metrics.to_csv(out_path, index=False)
        print(out_path)


if __name__ == "__main__":
    main()
