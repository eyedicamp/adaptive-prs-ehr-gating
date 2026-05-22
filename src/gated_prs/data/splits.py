from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import pandas as pd


@dataclass(frozen=True)
class Split:
    eids: pd.Series
    y: pd.Series


def _candidate_paths(splits_dir: Path, seed: int, split: str) -> list[Path]:
    # preferred: seed{seed}_{split}_eids_labels.csv
    cands = [
        splits_dir / f"seed{seed}_{split}_eids_labels.csv",
        splits_dir / f"seed{seed}_{split}_eids.csv",
    ]
    # test is often global (not per-seed)
    if split == "test":
        cands = [
            splits_dir / "test_eids_labels.csv",
            splits_dir / "test_eids.csv",
            *cands,  # allow per-seed if present
        ]
    return cands


def load_split(splits_dir: str | Path, seed: int, split: str,
               id_col: str = "eid", label_col: str = "label") -> Split:
    """Load split file. Accepts either *_eids_labels.csv or *_eids.csv (labels may be absent)."""
    split = split.lower()
    assert split in {"train", "val", "test"}
    splits_dir = Path(splits_dir)

    path = None
    for p in _candidate_paths(splits_dir, seed, split):
        if p.exists():
            path = p
            break
    if path is None:
        raise FileNotFoundError(f"Split file not found for seed={seed}, split={split} under {splits_dir}")

    df = pd.read_csv(path)
    if id_col not in df.columns:
        raise ValueError(f"{path} missing id_col={id_col}. columns={list(df.columns)[:10]}...")

    # label column could be:
    # - explicit label_col
    # - 'y', 'label', 'y_true'
    ycol = None
    for c in [label_col, "y_true", "y", "label"]:
        if c in df.columns:
            ycol = c
            break

    eids = df[id_col].astype(int)
    y = df[ycol].astype(int) if ycol is not None else pd.Series([pd.NA] * len(df), index=df.index)
    return Split(eids=eids, y=y)


def load_all_splits(splits_dir: str | Path, seed: int, id_col: str, label_col: str):
    tr = load_split(splits_dir, seed, "train", id_col=id_col, label_col=label_col)
    va = load_split(splits_dir, seed, "val", id_col=id_col, label_col=label_col)
    te = load_split(splits_dir, seed, "test", id_col=id_col, label_col=label_col)
    return tr, va, te
