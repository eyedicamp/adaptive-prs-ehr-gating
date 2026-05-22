#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from gated_prs.config import load_config
from gated_prs.data.io import load_ehr, load_prs
from gated_prs.data.splits import load_all_splits


def parse_args():
    parser = argparse.ArgumentParser(
        description="Validate controlled-access input tables and split files before training."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=0, help="Seed to validate split alignment.")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    ehr_df = load_ehr(
        cfg.data.ehr_csv,
        id_col=cfg.data.id_col,
        label_col=cfg.data.label_col,
        drop_cols=cfg.data.drop_from_ehr,
    )
    prs_df = load_prs(
        cfg.data.multi_prs_csv,
        id_col=cfg.data.id_col,
        prs_cols=cfg.data.prs_cols,
    )
    tr, va, te = load_all_splits(
        cfg.data.splits_dir,
        seed=args.seed,
        id_col=cfg.data.id_col,
        label_col=cfg.data.label_col,
    )

    print("Validated inputs")
    print(f"- EHR rows/cols: {ehr_df.shape[0]} / {ehr_df.shape[1]}")
    print(f"- PRS rows/cols: {prs_df.shape[0]} / {prs_df.shape[1]}")
    print(f"- PRS columns: {', '.join(cfg.data.prs_cols)}")
    print(
        f"- Split sizes (seed {args.seed}): "
        f"train={len(tr.eids)}, val={len(va.eids)}, test={len(te.eids)}"
    )
    print(
        "Note: this repository does not reconstruct raw UK Biobank extracts. "
        "It expects already derived, controlled-access tables at the paths in the config."
    )


if __name__ == "__main__":
    main()
