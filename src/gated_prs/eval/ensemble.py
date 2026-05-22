from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..train.predict import load_pred_csv


def _pred_path(preds_dir: str | Path, seed: int, model: str, split: str) -> Path:
    preds_dir = Path(preds_dir)
    split = split.lower()
    assert split in {"val", "test"}
    model_dir = preds_dir / f"seed{seed}" / model
    # accept several naming conventions
    cands = [
        model_dir / f"pred_{split}_{model}_seed{seed}.csv",
        model_dir / f"pred_{split}_{model}_seed{seed}.csv",  # duplicate for clarity
        model_dir / f"pred_{split}_{model}_seed{seed}.csv",
        model_dir / f"pred_{split}_{model}_seed{seed}.csv",
    ]
    # also accept older style names (from previous notebooks)
    cands += [
        preds_dir / f"pred_{split}_{model}_seed{seed}.csv",
        preds_dir / f"pred_{split}_{model}_seed{seed}.csv",
    ]
    for p in cands:
        if p.exists():
            return p
    # final: search within model_dir
    if model_dir.exists():
        for p in model_dir.glob(f"pred_{split}_*seed{seed}.csv"):
            return p
    raise FileNotFoundError(f"Prediction CSV not found for seed={seed}, model={model}, split={split} under {preds_dir}")


def build_ensemble(
    preds_dir: str | Path,
    split: str,
    model: str,
    seeds: List[int],
    need_logit: bool = True,
    need_w: bool = False,
    merge_how: str = "inner",   # <-- 추가
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Load per-seed prediction CSVs and build an ensemble by averaging.
    merge_how:
      - "inner": keep only eids present in ALL seeds (strict ensemble)
      - "outer": keep union of eids; average over available seeds per eid (useful for val when splits differ)
    Returns: (eids, y, p_ens, logit_ens, w_ens)
    """
    split = split.lower()
    assert split in {"val", "test"}
    assert merge_how in {"inner", "outer"}
    model = str(model)

    dfs = []
    for s in seeds:
        pth = _pred_path(preds_dir, s, model, split)
        df = load_pred_csv(pth, need_logit=need_logit, need_w=need_w)
        df = df[["eid", "y_true", "p"] + (["logit"] if "logit" in df.columns else []) + (["w_prs"] if "w_prs" in df.columns else [])]
        df = df.sort_values("eid").reset_index(drop=True)
        df = df.rename(
            columns={
                "p": f"p_{s}",
                **({"logit": f"logit_{s}"} if "logit" in df.columns else {}),
                **({"w_prs": f"w_{s}"} if "w_prs" in df.columns else {}),
            }
        )
        dfs.append(df)

    base = dfs[0]
    for df in dfs[1:]:
        base = base.merge(df, on=["eid", "y_true"], how=merge_how)

    p_cols = [c for c in base.columns if c.startswith("p_")]
    if len(p_cols) == 0:
        raise ValueError("No p_* columns after merge. Check prediction CSV columns.")
    base = base.dropna(subset=p_cols, how="all").reset_index(drop=True)

    if len(base) == 0:
        raise ValueError("No rows remain after merge. Check your split files / cohort intersection.")

    eids = base["eid"].values.astype(int)
    y = base["y_true"].values.astype(int)

    p_ens = base[p_cols].mean(axis=1, skipna=True).to_numpy(dtype=float)

    logit_ens = None
    logit_cols = [c for c in base.columns if c.startswith("logit_")]
    if len(logit_cols) > 0:
        logit_ens = base[logit_cols].mean(axis=1, skipna=True).to_numpy(dtype=float)

    w_ens = None
    w_cols = [c for c in base.columns if c.startswith("w_")]
    if len(w_cols) > 0:
        w_ens = base[w_cols].mean(axis=1, skipna=True).to_numpy(dtype=float)

    return eids, y, p_ens, logit_ens, w_ens


# === Seed-wise calibration (fit on val) -> apply on test -> ensemble on test ===
from ..train.predict import save_pred_csv
from .calibration import apply_calibration


def _pred_path(preds_dir: Path, seed: int, model: str, split: str) -> Path:
    # matches runner.py save path:
    # preds_dir/seed{seed}/{MODEL}/pred_{split}_{MODEL}_seed{seed}.csv
    return Path(preds_dir) / f"seed{seed}" / model / f"pred_{split}_{model}_seed{seed}.csv"


def _calibrated_pred_path(preds_dir: Path, seed: int, model: str, calibrated_tag: str) -> Path:
    return Path(preds_dir) / f"seed{seed}" / model / f"pred_test_{model}_seed{seed}_cal_{calibrated_tag}.csv"


def build_calibrated_test_ensemble(
    preds_dir: str | Path,
    model: str,
    seeds: List[int],
    calibrated_tag: str,
    merge_how: str = "inner",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    preds_dir = Path(preds_dir)
    assert merge_how in {"inner", "outer"}

    per_seed_test: Dict[int, pd.DataFrame] = {}
    for seed in seeds:
        path = _calibrated_pred_path(preds_dir, seed, model, calibrated_tag)
        if not path.exists():
            raise FileNotFoundError(f"Calibrated prediction CSV not found: {path}")
        df = load_pred_csv(path, need_logit=False).sort_values("eid").reset_index(drop=True)
        per_seed_test[seed] = df[["eid", "y_true", "p"]].rename(columns={"p": f"p_s{seed}"})

    seeds_sorted = list(seeds)
    base_seed = seeds_sorted[0]
    base = per_seed_test[base_seed]
    for seed in seeds_sorted[1:]:
        base = base.merge(per_seed_test[seed], on=["eid", "y_true"], how=merge_how)

    if len(base) == 0:
        raise ValueError(
            "After merging calibrated test preds across seeds, no overlapping eids remain.\n"
            "This means your test splits differ per seed.\n"
            "Fix: use a fixed test split shared across seeds, or set merge_how='outer' and handle NaNs."
        )

    p_cols = [c for c in base.columns if c.startswith("p_s")]
    base["p_ens"] = base[p_cols].mean(axis=1).values.astype(float)

    eids = base["eid"].values.astype(int)
    y = base["y_true"].values.astype(int)
    p_ens = base["p_ens"].values.astype(float)
    return eids, y, p_ens, base


def calibrate_per_seed_then_ensemble_test(
    preds_dir: str | Path,
    model: str,
    seeds: List[int],
    method: str = "isotonic",          # "isotonic" | "platt" | "temp"
    merge_how: str = "inner",          # "inner" keeps intersection across seeds on test
    save_calibrated_test: bool = True,
    calibrated_tag: Optional[str] = None,  # e.g., "iso" -> pred_test_{model}_seed{seed}_cal_iso.csv
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    For each seed:
      fit calibration on val predictions
      apply to test predictions
    Then ensemble calibrated test probabilities across seeds.

    Returns:
      eids_test, y_test, p_ens, df_merged (contains per-seed calibrated columns + p_ens)
    """
    preds_dir = Path(preds_dir)
    method = method.lower()
    need_logit = (method == "temp")

    per_seed_test: Dict[int, pd.DataFrame] = {}

    for seed in seeds:
        # load val/test preds for that seed
        pv = _pred_path(preds_dir, seed, model, "val")
        pt = _pred_path(preds_dir, seed, model, "test")

        if (not pv.exists()) or (not pt.exists()):
            raise FileNotFoundError(f"Missing pred csv.\n  val: {pv}\n  test: {pt}")

        df_val = load_pred_csv(pv, need_logit=need_logit).sort_values("eid").reset_index(drop=True)
        df_test = load_pred_csv(pt, need_logit=need_logit).sort_values("eid").reset_index(drop=True)

        y_val = df_val["y_true"].values.astype(int)
        p_val = df_val["p"].values.astype(float)
        p_test = df_test["p"].values.astype(float)

        logit_val = df_val["logit"].values.astype(float) if need_logit else None
        logit_test = df_test["logit"].values.astype(float) if need_logit else None

        # fit on val, apply to test
        p_test_cal, calibrator = apply_calibration(
            y_val=y_val,
            p_val=p_val,
            p_test=p_test,
            method=method,
            logit_val=logit_val,
            logit_test=logit_test,
        )

        df_out = df_test[["eid", "y_true"]].copy()
        df_out["p_cal"] = p_test_cal.astype(float)
        per_seed_test[seed] = df_out

        if save_calibrated_test:
            tag = calibrated_tag or method
            out_path = _calibrated_pred_path(preds_dir, seed, model, tag)
            save_pred_csv(out_path, {
                "eid": df_out["eid"].values.astype(int),
                "y_true": df_out["y_true"].values.astype(int),
                "p": df_out["p_cal"].values.astype(float),
            })

    # merge seeds on test
    seeds_sorted = list(seeds)
    base_seed = seeds_sorted[0]
    base = per_seed_test[base_seed].rename(columns={"p_cal": f"p_s{base_seed}"})

    for seed in seeds_sorted[1:]:
        df_s = per_seed_test[seed].rename(columns={"p_cal": f"p_s{seed}"})
        base = base.merge(df_s, on=["eid", "y_true"], how=merge_how)

    if len(base) == 0:
        raise ValueError(
            "After merging calibrated test preds across seeds, no overlapping eids remain.\n"
            "This means your test splits differ per seed.\n"
            "Fix: use a fixed test split shared across seeds, or set merge_how='outer' and handle NaNs."
        )

    p_cols = [c for c in base.columns if c.startswith("p_s")]
    base["p_ens"] = base[p_cols].mean(axis=1).values.astype(float)

    eids = base["eid"].values.astype(int)
    y = base["y_true"].values.astype(int)
    p_ens = base["p_ens"].values.astype(float)

    return eids, y, p_ens, base
