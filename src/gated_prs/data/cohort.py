from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd

from .io import infer_feature_cols, ensure_numeric


@dataclass
class AlignedData:
    eids: np.ndarray
    y: np.ndarray
    X_ehr: np.ndarray
    X_prs: np.ndarray
    ehr_cols: List[str]
    prs_cols: List[str]


def align_split(
    split_eids: pd.Series,
    split_y: Optional[pd.Series],
    ehr_df: pd.DataFrame,
    prs_df: pd.DataFrame,
    id_col: str,
    label_col: str,
    prs_cols: List[str],
    ehr_cols: Optional[List[str]] = None,
) -> AlignedData:
    """Return arrays aligned on intersection of (split_eids) ∩ (ehr) ∩ (prs)."""
    if ehr_cols is None:
        # exclude any PRS-like columns inside ehr_df by prefix
        ehr_cols = infer_feature_cols(ehr_df, id_col=id_col, label_col=label_col, exclude_prefixes=["PGS", "p262", "PRS"])
    # ensure numeric for EHR cols
    ehr_df = ehr_df[[id_col, label_col] + ehr_cols].copy()
    ehr_df = ensure_numeric(ehr_df, ehr_cols)
    prs_df = prs_df[[id_col] + prs_cols].copy()

    # split table
    split_tbl = pd.DataFrame({id_col: split_eids.astype(int)})
    if split_y is not None and split_y.notna().all():
        split_tbl["y_true"] = split_y.astype(int).values

    df = split_tbl.merge(ehr_df, on=id_col, how="inner").merge(prs_df, on=id_col, how="inner")
    if "y_true" in df.columns:
        y = df["y_true"].values.astype(int)
    else:
        # fallback to ehr label column
        y = df[label_col].astype(int).values

    eids = df[id_col].values.astype(int)
    X_ehr = df[ehr_cols].to_numpy(dtype=np.float32)
    X_prs = df[prs_cols].to_numpy(dtype=np.float32)
    return AlignedData(eids=eids, y=y, X_ehr=X_ehr, X_prs=X_prs, ehr_cols=ehr_cols, prs_cols=prs_cols)
