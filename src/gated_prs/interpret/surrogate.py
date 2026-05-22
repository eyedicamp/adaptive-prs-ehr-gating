from __future__ import annotations
from typing import Optional, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error

def _require_shap():
    try:
        import shap  # noqa
    except Exception as e:
        raise ImportError("shap is not installed. Install via: pip install shap") from e


def fit_surrogate_for_wprs(
    X: np.ndarray,
    w: np.ndarray,
    seed: int = 0,
) -> Tuple[HistGradientBoostingRegressor, dict]:
    Xtr, Xva, wtr, wva = train_test_split(X, w, test_size=0.2, random_state=seed)
    model = HistGradientBoostingRegressor(
        max_depth=6,
        learning_rate=0.05,
        max_iter=300,
        random_state=seed,
    )
    model.fit(Xtr, wtr)
    pred = model.predict(Xva)
    metrics = {
        "r2": float(r2_score(wva, pred)),
        "mae": float(mean_absolute_error(wva, pred)),
        "n_train": int(len(Xtr)),
        "n_val": int(len(Xva)),
    }
    return model, metrics


def surrogate_shap_tree(
    model,
    X_background: np.ndarray,
    X_explain: np.ndarray,
    feature_names: Optional[List[str]] = None,
    max_explain: int = 10000,
):
    _require_shap()
    import shap

    if X_explain.shape[0] > max_explain:
        X_explain = X_explain[:max_explain]

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_explain)

    if feature_names is None:
        feature_names = [f"f{i}" for i in range(X_explain.shape[1])]

    return sv, feature_names
