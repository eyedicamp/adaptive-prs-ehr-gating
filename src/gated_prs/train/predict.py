from __future__ import annotations
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd


def save_pred_csv(path: str | Path, out: Dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(out)
    # add prob if only logit
    if "p" not in df.columns and "logit" in df.columns:
        df["p"] = 1.0 / (1.0 + np.exp(-np.clip(df["logit"].values.astype(float), -50, 50)))
    df.to_csv(path, index=False)


def load_pred_csv(path: str | Path, need_logit: bool = False, need_w: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path)
    need = ["eid", "y_true", "p"]
    for c in need:
        if c not in df.columns:
            raise ValueError(f"{path} missing required column: {c}")
    if need_logit and "logit" not in df.columns:
        # approximate from p
        eps = 1e-6
        p = np.clip(df["p"].values, eps, 1-eps)
        df["logit"] = np.log(p / (1-p))
    if need_w and "w_prs" not in df.columns:
        raise ValueError(f"{path} missing w_prs")
    df["eid"] = df["eid"].astype(int)
    df["y_true"] = df["y_true"].astype(int)
    df["p"] = df["p"].astype(float)
    if "logit" in df.columns:
        df["logit"] = df["logit"].astype(float)
    return df
