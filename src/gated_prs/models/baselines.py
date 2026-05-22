from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def make_lr_pipeline(
    seed: int,
    max_iter: int = 2000,
    tol: float = 1e-3,
    C: float = 0.2,
    class_weight: str = "balanced",
    solver: str = "sag",
) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            penalty="l2",
            C=C,
            solver=solver,
            max_iter=max_iter,
            tol=tol,
            n_jobs=-1,
            class_weight=class_weight,
            random_state=seed,
        )),
    ])

def fit_lr(X_train: np.ndarray, y_train: np.ndarray, seed: int, **lr_kwargs) -> Pipeline:
    model = make_lr_pipeline(seed=seed, **lr_kwargs)
    model.fit(X_train, y_train)
    return model



def predict_lr(model: Pipeline, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    p = model.predict_proba(X)[:, 1]
    # logit with epsilon
    eps = 1e-6
    logit = np.log(np.clip(p, eps, 1-eps) / np.clip(1-p, eps, 1-eps))
    return p, logit
