from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..config import Config
from ..data.splits import load_all_splits
from ..data.cohort import align_split
from ..data.preprocess import fit_preprocessor
from ..data.dataset import TabDataset
from ..models.baselines import fit_lr, predict_lr
from ..models.fusion import ConcatMLP, EarlyFusion, ResidualPRS, TwoExpertGating, FTTransformerModel
from ..eval.metrics import compute_all
from ..utils.seed import seed_everything
from ..utils.paths import RunPaths, find_project_root
from ..utils.logging import get_logger
from .trainer import get_device, train_binary_classifier, predict_logits
from .predict import save_pred_csv


def _make_loader(X_ehr, X_prs, y, eids, batch_size: int, shuffle: bool, num_workers: int):
    ds = TabDataset(X_ehr, X_prs, y, eids)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True)


def run_seed_baselines(
    cfg: Config,
    ehr_df: pd.DataFrame,
    prs_df: pd.DataFrame,
    seed: int,
    paths: RunPaths,
    logger=None,
    baseline_models: Optional[List[str]] = None,
) -> pd.DataFrame:
    logger = logger or get_logger()
    seed_everything(seed)
    baseline_models = [m.upper() for m in (baseline_models or ["LR_EHR", "LR_PRS", "LR_EHR_PRS_CONCAT"])]

    tr, va, te = load_all_splits(cfg.data.splits_dir, seed, id_col=cfg.data.id_col, label_col=cfg.data.label_col)

    dtr = align_split(tr.eids, tr.y, ehr_df, prs_df, cfg.data.id_col, cfg.data.label_col, cfg.data.prs_cols)
    dva = align_split(va.eids, va.y, ehr_df, prs_df, cfg.data.id_col, cfg.data.label_col, cfg.data.prs_cols, ehr_cols=dtr.ehr_cols)
    dte = align_split(te.eids, te.y, ehr_df, prs_df, cfg.data.id_col, cfg.data.label_col, cfg.data.prs_cols, ehr_cols=dtr.ehr_cols)

    Xtr_e, Xva_e, Xte_e = dtr.X_ehr, dva.X_ehr, dte.X_ehr
    Xtr_p, Xva_p, Xte_p = dtr.X_prs, dva.X_prs, dte.X_prs
    ytr, yva, yte = dtr.y, dva.y, dte.y

    rows = []
    lr_kwargs = asdict(cfg.training.lr)
    lr_kwargs.pop("seed", None)

    if "LR_EHR" in baseline_models:
        m_e = fit_lr(Xtr_e, ytr, seed=seed, **lr_kwargs)
        p_va, logit_va = predict_lr(m_e, Xva_e)
        p_te, logit_te = predict_lr(m_e, Xte_e)
        save_pred_csv(paths.preds_dir / f"seed{seed}" / "LR_EHR" / f"pred_val_LR_EHR_seed{seed}.csv",
                      {"eid": dva.eids, "y_true": yva, "p": p_va, "logit": logit_va})
        save_pred_csv(paths.preds_dir / f"seed{seed}" / "LR_EHR" / f"pred_test_LR_EHR_seed{seed}.csv",
                      {"eid": dte.eids, "y_true": yte, "p": p_te, "logit": logit_te})
        rows.append({"seed": seed, "model": "LR_EHR", **{f"val_{k}":v for k,v in compute_all(yva, p_va, n_bins=cfg.eval.ece_bins).items()},
                     **{f"test_{k}":v for k,v in compute_all(yte, p_te, n_bins=cfg.eval.ece_bins).items()},
                     "n_train": len(ytr), "n_val": len(yva), "n_test": len(yte), "pos_rate_train": float(ytr.mean()), "pos_rate_test": float(yte.mean())})

    if "LR_PRS" in baseline_models:
        m_p = fit_lr(Xtr_p, ytr, seed=seed, **lr_kwargs)
        p_va, logit_va = predict_lr(m_p, Xva_p)
        p_te, logit_te = predict_lr(m_p, Xte_p)
        save_pred_csv(paths.preds_dir / f"seed{seed}" / "LR_PRS" / f"pred_val_LR_PRS_seed{seed}.csv",
                      {"eid": dva.eids, "y_true": yva, "p": p_va, "logit": logit_va})
        save_pred_csv(paths.preds_dir / f"seed{seed}" / "LR_PRS" / f"pred_test_LR_PRS_seed{seed}.csv",
                      {"eid": dte.eids, "y_true": yte, "p": p_te, "logit": logit_te})
        rows.append({"seed": seed, "model": "LR_PRS", **{f"val_{k}":v for k,v in compute_all(yva, p_va, n_bins=cfg.eval.ece_bins).items()},
                     **{f"test_{k}":v for k,v in compute_all(yte, p_te, n_bins=cfg.eval.ece_bins).items()},
                     "n_train": len(ytr), "n_val": len(yva), "n_test": len(yte), "pos_rate_train": float(ytr.mean()), "pos_rate_test": float(yte.mean())})

    if "LR_EHR_PRS_CONCAT" in baseline_models:
        Xtr_c = np.concatenate([Xtr_e, Xtr_p], axis=1)
        Xva_c = np.concatenate([Xva_e, Xva_p], axis=1)
        Xte_c = np.concatenate([Xte_e, Xte_p], axis=1)
        m_c = fit_lr(Xtr_c, ytr, seed=seed, **lr_kwargs)
        p_va, logit_va = predict_lr(m_c, Xva_c)
        p_te, logit_te = predict_lr(m_c, Xte_c)
        save_pred_csv(paths.preds_dir / f"seed{seed}" / "LR_EHR_PRS_concat" / f"pred_val_LR_EHR_PRS_concat_seed{seed}.csv",
                      {"eid": dva.eids, "y_true": yva, "p": p_va, "logit": logit_va})
        save_pred_csv(paths.preds_dir / f"seed{seed}" / "LR_EHR_PRS_concat" / f"pred_test_LR_EHR_PRS_concat_seed{seed}.csv",
                      {"eid": dte.eids, "y_true": yte, "p": p_te, "logit": logit_te})
        rows.append({"seed": seed, "model": "LR_EHR_PRS_concat", **{f"val_{k}":v for k,v in compute_all(yva, p_va, n_bins=cfg.eval.ece_bins).items()},
                     **{f"test_{k}":v for k,v in compute_all(yte, p_te, n_bins=cfg.eval.ece_bins).items()},
                     "n_train": len(ytr), "n_val": len(yva), "n_test": len(yte), "pos_rate_train": float(ytr.mean()), "pos_rate_test": float(yte.mean())})

    df = pd.DataFrame(rows)
    return df


def _prep_torch_arrays(dtr, dva, dte, standardize: bool = True):
    pre_e = fit_preprocessor(dtr.X_ehr, dtr.ehr_cols, standardize=standardize)
    pre_p = fit_preprocessor(dtr.X_prs, dtr.prs_cols, standardize=standardize)
    Xtr_e = pre_e.transform(dtr.X_ehr)
    Xva_e = pre_e.transform(dva.X_ehr)
    Xte_e = pre_e.transform(dte.X_ehr)
    Xtr_p = pre_p.transform(dtr.X_prs)
    Xva_p = pre_p.transform(dva.X_prs)
    Xte_p = pre_p.transform(dte.X_prs)
    return (Xtr_e, Xva_e, Xte_e, Xtr_p, Xva_p, Xte_p)


def run_seed_torch(cfg: Config, ehr_df: pd.DataFrame, prs_df: pd.DataFrame, seed: int, model_name: str, paths: RunPaths, logger=None) -> pd.DataFrame:
    logger = logger or get_logger()
    seed_everything(seed)

    tr, va, te = load_all_splits(cfg.data.splits_dir, seed, id_col=cfg.data.id_col, label_col=cfg.data.label_col)
    dtr = align_split(tr.eids, tr.y, ehr_df, prs_df, cfg.data.id_col, cfg.data.label_col, cfg.data.prs_cols)
    dva = align_split(va.eids, va.y, ehr_df, prs_df, cfg.data.id_col, cfg.data.label_col, cfg.data.prs_cols, ehr_cols=dtr.ehr_cols)
    dte = align_split(te.eids, te.y, ehr_df, prs_df, cfg.data.id_col, cfg.data.label_col, cfg.data.prs_cols, ehr_cols=dtr.ehr_cols)

    # preprocess (impute+scale)
    Xtr_e, Xva_e, Xte_e, Xtr_p, Xva_p, Xte_p = _prep_torch_arrays(dtr, dva, dte, standardize=True)

    tcfg = cfg.training.torch
    train_loader = _make_loader(Xtr_e, Xtr_p, dtr.y, dtr.eids, batch_size=tcfg.batch_size, shuffle=True, num_workers=tcfg.num_workers)
    val_loader = _make_loader(Xva_e, Xva_p, dva.y, dva.eids, batch_size=tcfg.batch_size, shuffle=False, num_workers=tcfg.num_workers)
    test_loader = _make_loader(Xte_e, Xte_p, dte.y, dte.eids, batch_size=tcfg.batch_size, shuffle=False, num_workers=tcfg.num_workers)

    ehr_dim = Xtr_e.shape[1]
    prs_dim = Xtr_p.shape[1]

    model_name = model_name.upper()
    if model_name == "MLP_CONCAT":
        hidden = cfg.training.torch.fusion_hidden  # reuse fusion_hidden for concat MLP size
        model = ConcatMLP(ehr_dim + prs_dim, hidden, dropout=tcfg.dropout)
    elif model_name == "EARLY_FUSION":
        model = EarlyFusion(ehr_dim, prs_dim, tcfg.ehr_hidden, tcfg.prs_hidden, tcfg.fusion_hidden, dropout=tcfg.dropout)
    elif model_name == "RESIDUAL_PRS":
        model = ResidualPRS(ehr_dim, prs_dim, tcfg.ehr_hidden, tcfg.prs_hidden, dropout=tcfg.dropout)
    elif model_name in {"GATING_2EXPERT", "TWOEXPERTGATING"}:
        model = TwoExpertGating(ehr_dim, prs_dim, tcfg.ehr_hidden, tcfg.prs_hidden, gate_hidden=[128, 64], dropout=tcfg.dropout)
    elif model_name in {"FTT", "FTTRANSFORMER"}:
        model = FTTransformerModel(ehr_dim + prs_dim, n_blocks=3)
    else:
        raise ValueError(f"Unknown torch model: {model_name}")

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

    # predictions
    out_val = predict_logits(model, val_loader, device)
    out_test = predict_logits(model, test_loader, device)
    out_val["p"] = 1.0 / (1.0 + np.exp(-np.clip(out_val["logit"], -50, 50)))
    out_test["p"] = 1.0 / (1.0 + np.exp(-np.clip(out_test["logit"], -50, 50)))

    def _add_decomp(out: Dict[str, np.ndarray]) -> None:
        """Enrich prediction dict with expert contributions if available."""
        required = {"w_prs", "logit_ehr", "logit_prs"}
        if not required.issubset(out.keys()):
            return
        w = out["w_prs"].astype(float)
        logit_e = out["logit_ehr"].astype(float)
        logit_p = out["logit_prs"].astype(float)
        out["contrib_ehr"] = (1.0 - w) * logit_e
        out["contrib_prs"] = w * logit_p
        out["logit_mix"] = out["logit"].astype(float)
        out["p_mix"] = out.get("p", 1.0 / (1.0 + np.exp(-np.clip(out["logit_mix"], -50, 50))))

    _add_decomp(out_val)
    _add_decomp(out_test)

    # save
    save_pred_csv(paths.preds_dir / f"seed{seed}" / model_name / f"pred_val_{model_name}_seed{seed}.csv", out_val)
    save_pred_csv(paths.preds_dir / f"seed{seed}" / model_name / f"pred_test_{model_name}_seed{seed}.csv", out_test)

    row = {
        "seed": seed,
        "model": model_name,
        **{f"val_{k}": v for k, v in compute_all(out_val["y_true"], out_val["p"], n_bins=cfg.eval.ece_bins).items()},
        **{f"test_{k}": v for k, v in compute_all(out_test["y_true"], out_test["p"], n_bins=cfg.eval.ece_bins).items()},
        "n_train": len(dtr.y), "n_val": len(dva.y), "n_test": len(dte.y),
        "pos_rate_train": float(dtr.y.mean()), "pos_rate_test": float(dte.y.mean()),
    }
    return pd.DataFrame([row])
