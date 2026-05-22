from __future__ import annotations
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


def load_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Not found: {path}")
    return pd.read_csv(path)


def ensure_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    for c in cols:
        if c not in df.columns:
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_ehr(
    ehr_csv: str | Path,
    id_col: str,
    label_col: str,
    drop_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    df = load_table(ehr_csv)
    if id_col not in df.columns:
        raise ValueError(f"EHR table missing {id_col}: {ehr_csv}")
    if label_col not in df.columns:
        raise ValueError(f"EHR table missing {label_col}: {ehr_csv}")

    drop_cols = drop_cols or []
    drop_cols = [c for c in drop_cols if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    df[id_col] = df[id_col].astype(int)
    df[label_col] = pd.to_numeric(df[label_col], errors="coerce").astype("Int64")
    return df


def load_prs(
    prs_csv: str | Path,
    id_col: str,
    prs_cols: List[str],
) -> pd.DataFrame:
    df = load_table(prs_csv)
    if id_col not in df.columns:
        raise ValueError(f"PRS table missing {id_col}: {prs_csv}")
    missing = [c for c in prs_cols if c not in df.columns]
    if missing:
        raise ValueError(f"PRS table missing columns: {missing}")
    df = df[[id_col] + prs_cols].copy()
    df[id_col] = df[id_col].astype(int)
    df = ensure_numeric(df, prs_cols)
    return df


def infer_feature_cols(df: pd.DataFrame, id_col: str, label_col: str, exclude_prefixes: Optional[List[str]] = None) -> List[str]:
    exclude_prefixes = exclude_prefixes or []
    cols = []
    for c in df.columns:
        if c in (id_col, label_col):
            continue
        if any(str(c).startswith(p) for p in exclude_prefixes):
            continue
        cols.append(c)
    return cols
