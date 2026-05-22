#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# local imports without install
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from gated_prs.config import load_config
from gated_prs.utils.paths import find_project_root, RunPaths
from gated_prs.data.io import load_ehr, load_prs
from gated_prs.data.splits import load_all_splits
from gated_prs.data.cohort import align_split
from gated_prs.data.preprocess import fit_preprocessor
from gated_prs.data.dataset import TabDataset
from gated_prs.models.baselines import fit_lr
from gated_prs.models.fusion import TwoExpertGating
from gated_prs.train.trainer import train_binary_classifier, get_device
from gated_prs.train.predict import load_pred_csv
from gated_prs.utils.seed import seed_everything
from gated_prs.eval.metrics import compute_all
from gated_prs.interpret.shap_utils import shap_for_lr_pipeline, shap_summary_df
from gated_prs.interpret.gate_weight import (
    load_gate_weight_ensemble,
    attach_age_sex,
    summarize_wprs_by_age_sex,
    plot_w_prs_by_agebin,
)
from gated_prs.interpret.decomposition import (
    plot_individual_contribs,
    plot_group_deciles,
    plot_w_hist_by_outcome,
)
from gated_prs.interpret.ig_utils import integrated_gradients_prs, aggregate_importance, plot_topk_importance
from torch.utils.data import DataLoader


def parse_args():
    p = argparse.ArgumentParser(description="Interpretation pipeline: SHAP, gating weights, IG.")
    p.add_argument("--config", type=str, default="configs/default.yaml", help="Path to config YAML.")
    p.add_argument("--run-name", type=str, default=None, help="Override run_name in config.")
    p.add_argument("--seed", type=int, default=0, help="Seed to use for fit/plots.")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="Seeds for ensemble gate weights (default: config.training.seeds).")
    p.add_argument("--ig-steps", type=int, default=64, help="Integrated gradients steps.")
    p.add_argument("--ig-max-samples", type=int, default=512, help="Max samples for IG computation.")
    p.add_argument("--ig-baseline", type=str, default="zero", choices=["zero", "mean"], help="Baseline for PRS IG.")
    p.add_argument("--topk", type=int, default=20, help="Top-k features for plots.")
    return p.parse_args()


def ensure_dirs(run_dir: Path) -> Tuple[Path, Path]:
    figs = run_dir / "figs"
    tables = run_dir / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    return figs, tables


def fit_lr_concat(cfg, ehr_df, prs_df, seed: int):
    tr, va, te = load_all_splits(cfg.data.splits_dir, seed, id_col=cfg.data.id_col, label_col=cfg.data.label_col)
    dtr = align_split(tr.eids, tr.y, ehr_df, prs_df, cfg.data.id_col, cfg.data.label_col, cfg.data.prs_cols)
    dte = align_split(te.eids, te.y, ehr_df, prs_df, cfg.data.id_col, cfg.data.label_col, cfg.data.prs_cols, ehr_cols=dtr.ehr_cols)

    Xtr_c = np.concatenate([dtr.X_ehr, dtr.X_prs], axis=1)
    Xte_c = np.concatenate([dte.X_ehr, dte.X_prs], axis=1)
    feature_names = list(dtr.ehr_cols) + list(dtr.prs_cols)

    lr = fit_lr(Xtr_c, dtr.y, seed=seed, **{})
    return lr, (Xtr_c, dtr.y, dtr.eids), (Xte_c, dte.y, dte.eids), feature_names


def shap_lr(lr_model, Xb, Xe, feature_names, topk: int, figs_dir: Path, tables_dir: Path):
    shap_values, expected_value, Xe_used, feat_names = shap_for_lr_pipeline(
        lr_model, X_background=Xb, X_explain=Xe, feature_names=feature_names
    )
    df_imp = shap_summary_df(shap_values, feat_names)
    df_imp.to_csv(tables_dir / "shap_importance_lr.csv", index=False)

    top = df_imp.head(topk)
    plt.figure(figsize=(8, max(4, 0.3 * len(top))))
    plt.barh(top["feature"][::-1], top["mean_abs_shap"][::-1])
    plt.xlabel("mean |SHAP| (logit)")
    plt.title("LR_EHR_PRS_concat SHAP top features")
    plt.tight_layout()
    plt.savefig(figs_dir / "shap_top_features_lr.png", dpi=200)
    return df_imp


def logit_clip(x, eps=1e-6):
    x = np.clip(x, eps, 1 - eps)
    return np.log(x / (1 - x))


def regress_wprs(df_with_age_sex: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    df = df_with_age_sex.dropna(subset=["w_prs", "age", "sex"]).copy()
    y = logit_clip(df["w_prs"].to_numpy(float))
    X = np.stack([
        np.ones(len(df)),
        df["age"].to_numpy(float),
        df["sex"].to_numpy(float),
        (df["age"] * df["sex"]).to_numpy(float),
    ], axis=1)
    # OLS
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    # leverage
    H = X @ XtX_inv @ X.T
    h = np.clip(np.diag(H), 1e-12, 1 - 1e-12)
    # HC3 covariance
    S = np.diag((resid / (1 - h)) ** 2)
    cov = XtX_inv @ X.T @ S @ X @ XtX_inv
    se = np.sqrt(np.diag(cov))
    t = beta / se
    # two-sided p using normal approx
    from math import erf
    v_erf = np.vectorize(erf)
    p = 2 * (1 - 0.5 * (1 + v_erf(np.abs(t) / np.sqrt(2))))
    terms = ["intercept", "age", "sex", "age:sex"]
    out = pd.DataFrame({"term": terms, "coef": beta, "se_HC3": se, "t": t, "p_two_sided": p})
    out.to_csv(tables_dir / "wprs_age_sex_regression.csv", index=False)
    return out


def load_gate_preds(paths: RunPaths, seed: int, model: str = "GATING_2EXPERT"):
    path = paths.preds_dir / f"seed{seed}" / model / f"pred_test_{model}_seed{seed}.csv"
    df = load_pred_csv(path, need_logit=True)
    # contributions might already be present; compute if missing
    if {"w_prs", "logit_ehr", "logit_prs"}.issubset(df.columns):
        w = df["w_prs"].to_numpy(float)
        logit_e = df["logit_ehr"].to_numpy(float)
        logit_p = df["logit_prs"].to_numpy(float)
        df["contrib_ehr"] = (1 - w) * logit_e
        df["contrib_prs"] = w * logit_p
        df["logit_mix"] = df["logit"]
        df["p_mix"] = df["p"]
    return df


def train_gating_for_ig(cfg, ehr_df, prs_df, seed: int):
    from gated_prs.train.runner import _make_loader  # reuse existing helper
    tr, va, te = load_all_splits(cfg.data.splits_dir, seed, id_col=cfg.data.id_col, label_col=cfg.data.label_col)
    dtr = align_split(tr.eids, tr.y, ehr_df, prs_df, cfg.data.id_col, cfg.data.label_col, cfg.data.prs_cols)
    dva = align_split(va.eids, va.y, ehr_df, prs_df, cfg.data.id_col, cfg.data.label_col, cfg.data.prs_cols, ehr_cols=dtr.ehr_cols)
    dte = align_split(te.eids, te.y, ehr_df, prs_df, cfg.data.id_col, cfg.data.label_col, cfg.data.prs_cols, ehr_cols=dtr.ehr_cols)

    pre_e = fit_preprocessor(dtr.X_ehr, dtr.ehr_cols, standardize=True)
    pre_p = fit_preprocessor(dtr.X_prs, dtr.prs_cols, standardize=True)
    Xtr_e = pre_e.transform(dtr.X_ehr)
    Xva_e = pre_e.transform(dva.X_ehr)
    Xte_e = pre_e.transform(dte.X_ehr)
    Xtr_p = pre_p.transform(dtr.X_prs)
    Xva_p = pre_p.transform(dva.X_prs)
    Xte_p = pre_p.transform(dte.X_prs)

    tcfg = cfg.training.torch
    train_loader = _make_loader(Xtr_e, Xtr_p, dtr.y, dtr.eids, batch_size=tcfg.batch_size, shuffle=True, num_workers=tcfg.num_workers)
    val_loader = _make_loader(Xva_e, Xva_p, dva.y, dva.eids, batch_size=tcfg.batch_size, shuffle=False, num_workers=tcfg.num_workers)

    model = TwoExpertGating(
        ehr_dim=Xtr_e.shape[1],
        prs_dim=Xtr_p.shape[1],
        ehr_hidden=tcfg.ehr_hidden,
        prs_hidden=tcfg.prs_hidden,
        gate_hidden=[128, 64],
        dropout=tcfg.dropout,
    )
    device = get_device(cfg.training.use_cuda)
    res = train_binary_classifier(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=tcfg.epochs,
        lr=tcfg.lr,
        weight_decay=tcfg.weight_decay,
        patience=tcfg.patience,
        fp16=tcfg.fp16,
        monitor="AUROC",
    )
    model.load_state_dict(res.best_state_dict)
    model.to(device)
    model.eval()
    return model, (Xte_e, Xte_p, dte.y)


def main():
    args = parse_args()
    seed_everything(args.seed)
    root = find_project_root(Path.cwd())
    cfg = load_config(args.config)
    if args.run_name:
        cfg.run_name = args.run_name
    paths = RunPaths.from_root(root, cfg.run_name)
    figs_dir, tables_dir = ensure_dirs(paths.run_dir)
    seeds_for_gate = list(args.seeds) if args.seeds is not None else list(cfg.training.seeds)

    # load data
    ehr_df = load_ehr(cfg.data.ehr_csv, id_col=cfg.data.id_col, label_col=cfg.data.label_col, drop_cols=cfg.data.drop_from_ehr)
    prs_df = load_prs(cfg.data.multi_prs_csv, id_col=cfg.data.id_col, prs_cols=cfg.data.prs_cols)

    # 1) SHAP for LR_EHR_PRS_concat
    lr_model, (Xtr_c, ytr, _), (Xte_c, yte, _), feat_names = fit_lr_concat(cfg, ehr_df, prs_df, seed=args.seed)
    shap_lr(lr_model, Xb=Xtr_c, Xe=Xte_c, feature_names=feat_names, topk=args.topk, figs_dir=figs_dir, tables_dir=tables_dir)

    # 2) Gate weight analysis (ensemble over seeds)
    df_gate = load_gate_weight_ensemble(
        preds_dir=paths.preds_dir,
        model="GATING_2EXPERT",
        seeds=seeds_for_gate,
        split="test",
        merge_how="inner",
    )
    df_gate_age, _, _ = attach_age_sex(ehr_df, df_gate, eid_col=cfg.data.id_col)
    regress_wprs(df_gate_age, tables_dir=tables_dir)
    summarize_wprs_by_age_sex(df_gate_age, n_age_bins=10)
    plot_w_prs_by_agebin(df_gate_age, save_path=figs_dir / "w_prs_by_agebin.png")
    plot_w_hist_by_outcome(df_gate_age, save_path=figs_dir / "w_prs_hist.png")

    # 3) Expert decomposition plots (single seed preds)
    pred_df = load_gate_preds(paths, seed=args.seed, model="GATING_2EXPERT")
    plot_individual_contribs(pred_df, sort_by="w_prs", top_k=args.topk, title="Expert contrib (top-k w_prs)", save_path=figs_dir / "expert_decomp_individual_topk.png")
    plot_group_deciles(pred_df, title="Contribution by w_prs decile", save_path=figs_dir / "expert_decomp_group_deciles.png")

    # 4) PRS IG (train gating for this seed)
    model, (Xe, Xp, y_true) = train_gating_for_ig(cfg, ehr_df, prs_df, seed=args.seed)
    max_n = min(len(Xp), args.ig_max_samples)
    Xe_sub = Xe[:max_n]
    Xp_sub = Xp[:max_n]
    if args.ig_baseline == "mean":
        baseline = Xp.mean(axis=0)
    else:
        baseline = np.zeros_like(Xp[0])
    attributions = integrated_gradients_prs(
        model=model,
        x_ehr=Xe_sub,
        x_prs=Xp_sub,
        baseline_prs=baseline,
        steps=args.ig_steps,
        use_final_logit=False,
    )
    imp_df = aggregate_importance(attributions, feature_names=cfg.data.prs_cols, use_abs=True)
    imp_df.to_csv(tables_dir / "prs_ig_importance.csv", index=False)
    plot_topk_importance(imp_df, k=args.topk, title="PRS expert IG top features", save_path=figs_dir / "prs_ig_top_features.png")

    print("Saved figs to:", figs_dir)
    print("Saved tables to:", tables_dir)


if __name__ == "__main__":
    main()
