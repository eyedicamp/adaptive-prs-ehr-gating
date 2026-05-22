from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


@dataclass
class Preprocessor:
    """Simple numeric preprocessing: impute + optional standardize."""
    imputer: SimpleImputer
    scaler: Optional[StandardScaler]
    feature_names: List[str]

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = self.imputer.transform(X)
        if self.scaler is not None:
            X = self.scaler.transform(X)
        return X


def fit_preprocessor(X_train: np.ndarray, feature_names: List[str], standardize: bool = True) -> Preprocessor:
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X_train)
    scaler = None
    if standardize:
        scaler = StandardScaler()
        X_imp = scaler.fit_transform(X_imp)
    return Preprocessor(imputer=imputer, scaler=scaler, feature_names=feature_names)
