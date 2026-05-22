from __future__ import annotations
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd


def _try_import_shap():
    """Try importing `shap`.

    Some environments have binary/numba/coverage conflicts that make `shap` fail
    at import time. We therefore fall back to an exact closed-form explanation
    for linear models when `shap` is unavailable.
    """
    try:
        import shap  # type: ignore
        return shap
    except Exception:
        return None


def _linear_shap_for_lr_pipeline(
    lr_pipeline,
    X_background: np.ndarray,
    X_explain: np.ndarray,
    feature_names: list[str] | None = None,
    max_explain: int = 5000,
):
    """Closed-form SHAP-like attributions for a sklearn LR pipeline.

    For a linear model on transformed features z:
        f(z) = b + w^T z

    Using the background mean E[z] as baseline, the per-feature contribution for
    a sample is:
        phi_j = (z_j - E[z]_j) * w_j

    This yields additive explanations on the logit scale.
    """
    pre = lr_pipeline[:-1]
    lr = lr_pipeline[-1]

    Xb = pre.transform(X_background)
    Xe = pre.transform(X_explain)
    if Xe.shape[0] > max_explain:
        Xe = Xe[:max_explain]

    w = np.asarray(lr.coef_).reshape(-1)
    b = float(np.asarray(lr.intercept_).reshape(-1)[0])
    mu = np.mean(Xb, axis=0)

    shap_values = (Xe - mu) * w
    expected_value = b + float(mu @ w)

    if feature_names is None:
        feature_names = [f"f{i}" for i in range(Xe.shape[1])]

    return shap_values, expected_value, Xe, feature_names


def shap_for_lr_pipeline(
    lr_pipeline,
    X_background: np.ndarray,
    X_explain: np.ndarray,
    feature_names: Optional[List[str]] = None,
    max_explain: int = 5000,
):
    """
    lr_pipeline: sklearn Pipeline [imputer, scaler, lr]
    shap values are computed in transformed space.
    Returns: shap_values (n, d), expected_value, X_explain_used (transformed), feature_names
    """
    shap = _try_import_shap()

    # split pipeline
    pre = lr_pipeline[:-1]
    lr = lr_pipeline[-1]

    Xb = pre.transform(X_background)
    Xe = pre.transform(X_explain)

    if Xe.shape[0] > max_explain:
        Xe = Xe[:max_explain]

    if shap is None:
        # fallback (exact for linear model on transformed space)
        return _linear_shap_for_lr_pipeline(
            lr_pipeline,
            X_background=X_background,
            X_explain=X_explain,
            feature_names=feature_names,
            max_explain=max_explain,
        )

    explainer = shap.LinearExplainer(lr, Xb, feature_perturbation="interventional")
    sv = explainer.shap_values(Xe)
    ev = explainer.expected_value

    if feature_names is None:
        feature_names = [f"f{i}" for i in range(Xe.shape[1])]

    return sv, ev, Xe, feature_names


def shap_summary_df(shap_values: np.ndarray, feature_names: List[str]) -> pd.DataFrame:
    """
    mean(|shap|) 기준 global importance 표
    """
    imp = np.mean(np.abs(shap_values), axis=0)
    df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": imp})
    return df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
