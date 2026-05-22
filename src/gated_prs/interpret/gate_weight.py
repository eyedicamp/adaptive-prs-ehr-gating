from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

import numpy as np
import pandas as pd

from gated_prs.eval.ensemble import build_ensemble


AGE_CANDS = ["age", "Age", "age_at_recruitment", "p21022", "p21022_i0", "p21022-0.0"]
SEX_CANDS = ["sex", "Sex", "p31", "p31_i0", "p31-0.0"]  # 보통 0/1 또는 1/2
# one-hot 케이스 (male/female)
SEX_ONEHOT_PAIRS = [
    ("p31_Male", "p31_Female"),
    ("sex_Male", "sex_Female"),
    ("Sex_Male", "Sex_Female"),
    ("p31_male", "p31_female"),
]


def find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def normalize_sex(series: pd.Series) -> pd.Series:
    """
    UKB sex: 보통 1=Male, 0/2=Female 케이스 등 변형 있음.
    최대한 0/1로 맞춤.
    """
    s = series.copy()
    # 흔한 케이스: 1/2
    uniq = pd.unique(s.dropna())
    if set(uniq).issubset({1, 2}):
        # 1=male, 2=female 로 가정 -> male=1, female=0
        return (s == 1).astype(int)
    # 이미 0/1이면 그대로
    if set(uniq).issubset({0, 1}):
        return s.astype(int)
    # 그 외는 그냥 factorize
    codes, _ = pd.factorize(s)
    return pd.Series(codes, index=s.index)


def infer_sex_onehot(df: pd.DataFrame) -> Optional[pd.Series]:
    """one-hot (male/female) 두 컬럼이 있을 때 sex=1(male)/0(female) 시리즈 반환."""
    for male_col, female_col in SEX_ONEHOT_PAIRS:
        if male_col in df.columns and female_col in df.columns:
            male = df[male_col].fillna(0)
            female = df[female_col].fillna(0)
            # 기본적으로 male==1이면 1, 그렇지 않으면 0
            return (male >= female).astype(int)
    return None


def load_gate_weight_ensemble(
    preds_dir,
    model: str,
    seeds: List[int],
    split: str = "test",
    merge_how: str = "inner",
) -> pd.DataFrame:
    """
    build_ensemble에서 w_ens까지 받아서 DataFrame으로 반환.
    반환 컬럼: eid, y_true, p_ens, w_prs_ens
    """
    eids, y, p_ens, _, w_ens = build_ensemble(
        preds_dir=preds_dir,
        split=split,
        model=model,
        seeds=seeds,
        need_logit=False,
        need_w=True,
        merge_how=merge_how,
    )
    if w_ens is None:
        raise ValueError(
            "Ensemble weight w_ens is None. "
            "Your prediction CSVs likely do not contain 'w_prs'. "
            "Fix: save w_prs during GATE prediction."
        )
    out = pd.DataFrame({"eid": eids, "y_true": y, "p_ens": p_ens, "w_prs": w_ens})
    return out


def attach_age_sex(
    df_ehr: pd.DataFrame,
    df_gate: pd.DataFrame,
    eid_col: str = "eid",
) -> Tuple[pd.DataFrame, str, str]:
    """
    df_ehr: eid 포함 EHR 테이블
    df_gate: eid, w_prs 포함
    return: merged_df, age_col, sex_col_norm
    """
    if eid_col not in df_ehr.columns:
        raise ValueError(f"df_ehr must contain '{eid_col}' column.")
    age_col = find_col(df_ehr, AGE_CANDS)
    sex_col = find_col(df_ehr, SEX_CANDS)
    sex_series = None
    # one-hot 탐색
    if sex_col is None:
        sex_series = infer_sex_onehot(df_ehr)

    if age_col is None or (sex_col is None and sex_series is None):
        raise ValueError(
            f"Cannot find age/sex columns.\n"
            f"  age candidates: {AGE_CANDS}\n"
            f"  sex candidates: {SEX_CANDS} or one-hot pairs {SEX_ONEHOT_PAIRS}\n"
            f"  df_ehr columns (head): {list(df_ehr.columns)[:50]}"
        )

    keep_cols = [c for c in [eid_col, age_col, sex_col] if c is not None]
    keep = df_ehr[keep_cols].copy()
    keep = keep.rename(columns={eid_col: "eid", age_col: "age"})

    if sex_series is not None:
        keep["sex"] = sex_series.values
    else:
        keep = keep.rename(columns={sex_col: "sex_raw"})
        keep["sex"] = normalize_sex(keep["sex_raw"])

    merged = df_gate.merge(keep[["eid", "age", "sex"]], on="eid", how="inner")
    return merged, "age", "sex"


def summarize_wprs_by_age_sex(
    df: pd.DataFrame,
    age_col: str = "age",
    sex_col: str = "sex",
    n_age_bins: int = 10,
) -> Dict[str, pd.DataFrame]:
    """
    반환:
      - overall: sex별 평균/중앙값 등
      - age_bins: age quantile bin별 w_prs 요약 (전체/성별)
    """
    out: Dict[str, pd.DataFrame] = {}

    overall = df.groupby(sex_col)["w_prs"].agg(
        n="count", mean="mean", median="median", std="std"
    ).reset_index()
    out["overall_by_sex"] = overall

    # age quantile bins
    df2 = df.copy()
    df2["age_bin"] = pd.qcut(df2[age_col], q=n_age_bins, duplicates="drop")
    by_age = df2.groupby("age_bin")["w_prs"].agg(n="count", mean="mean", median="median").reset_index()
    out["by_agebin_all"] = by_age

    by_age_sex = df2.groupby(["age_bin", sex_col])["w_prs"].agg(
        n="count", mean="mean", median="median"
    ).reset_index()
    out["by_agebin_sex"] = by_age_sex

    return out


# =========================
# Backward-compatible wrappers
# =========================
from pathlib import Path
import matplotlib.pyplot as plt


def merge_w_prs_with_ehr(
    ehr_df: pd.DataFrame,
    preds_dir,
    model: str,
    seeds: List[int],
    split: str = "test",
    merge_how: str = "inner",
    eid_col: str = "eid",
) -> pd.DataFrame:
    """
    NOTE: wrapper to match the notebook import name.
    1) load ensemble (eid, y_true, p_ens, w_prs)
    2) attach age/sex from ehr_df
    Returns merged df with: eid, y_true, p_ens, w_prs, age, sex
    """
    df_gate = load_gate_weight_ensemble(
        preds_dir=preds_dir,
        model=model,
        seeds=seeds,
        split=split,
        merge_how=merge_how,
    )
    merged, _, _ = attach_age_sex(df_ehr=ehr_df, df_gate=df_gate, eid_col=eid_col)
    return merged


def plot_w_prs_by_agebin(
    df: pd.DataFrame,
    age_col: str = "age",
    sex_col: str = "sex",
    n_age_bins: int = 10,
    stat: str = "mean",          # "mean" | "median"
    title: str = "PRS gating weight by age (quantile bins)",
    save_path: Optional[str | Path] = None,
):
    """
    Plot w_prs vs age quantile bins. If sex_col exists, plot stratified curves too.
    Assumes df has columns: w_prs, age, sex(optional)
    """
    if "w_prs" not in df.columns:
        raise ValueError("df must contain 'w_prs' column.")
    if age_col not in df.columns:
        raise ValueError(f"df must contain '{age_col}' column.")

    stat = stat.lower()
    if stat not in {"mean", "median"}:
        raise ValueError("stat must be 'mean' or 'median'.")

    d = df.copy()
    d = d.dropna(subset=[age_col, "w_prs"]).reset_index(drop=True)

    # quantile bins
    d["age_bin"] = pd.qcut(d[age_col], q=n_age_bins, duplicates="drop")
    # nice x labels: bin midpoints
    mids = d.groupby("age_bin")[age_col].mean()

    plt.figure(figsize=(8, 4.5))
    # overall
    g_all = d.groupby("age_bin")["w_prs"].agg(stat)
    plt.plot(mids.values, g_all.values, marker="o", label=f"All ({stat})")

    # sex-stratified if possible
    if sex_col in d.columns:
        for sex_val, lab in [(0, "Female(0)"), (1, "Male(1)")]:
            dd = d[d[sex_col] == sex_val]
            if len(dd) == 0:
                continue
            g = dd.groupby("age_bin")["w_prs"].agg(stat)
            # align x with mids (some bins may be missing)
            x = mids.loc[g.index].values
            plt.plot(x, g.values, marker="o", label=f"{lab} ({stat})")

    plt.xlabel("Age (bin midpoint)")
    plt.ylabel("w_prs (PRS expert weight)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
    plt.show()
