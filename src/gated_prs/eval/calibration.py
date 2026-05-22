from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


@dataclass
class PlattCalibrator:
    lr: LogisticRegression

    @staticmethod
    def fit(y_val: np.ndarray, p_val: np.ndarray) -> "PlattCalibrator":
        z = logit(p_val).reshape(-1, 1)
        lr = LogisticRegression(solver="lbfgs")
        lr.fit(z, y_val.astype(int))
        return PlattCalibrator(lr=lr)

    def predict(self, p: np.ndarray) -> np.ndarray:
        z = logit(p).reshape(-1, 1)
        return self.lr.predict_proba(z)[:, 1]


@dataclass
class IsotonicCalibrator:
    iso: IsotonicRegression

    @staticmethod
    def fit(y_val: np.ndarray, p_val: np.ndarray) -> "IsotonicCalibrator":
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p_val.astype(float), y_val.astype(int))
        return IsotonicCalibrator(iso=iso)

    def predict(self, p: np.ndarray) -> np.ndarray:
        return self.iso.predict(p.astype(float))


@dataclass
class TemperatureCalibrator:
    T: float

    @staticmethod
    def fit_from_logits(y_val: np.ndarray, logit_val: np.ndarray, max_iter: int = 2000, lr: float = 0.01) -> "TemperatureCalibrator":
        """Fit temperature T>0 by minimizing NLL on val logits."""
        import torch
        y = torch.tensor(y_val.astype(np.float32))
        z = torch.tensor(logit_val.astype(np.float32))
        t = torch.tensor(1.0, requires_grad=True)
        opt = torch.optim.Adam([t], lr=lr)

        for _ in range(max_iter):
            opt.zero_grad()
            # ensure positive T
            T = torch.nn.functional.softplus(t) + 1e-6
            p = torch.sigmoid(z / T)
            # NLL
            loss = -(y * torch.log(p + 1e-12) + (1 - y) * torch.log(1 - p + 1e-12)).mean()
            loss.backward()
            opt.step()
        T_final = float((torch.nn.functional.softplus(t) + 1e-6).detach().cpu().numpy())
        return TemperatureCalibrator(T=T_final)

    def predict_from_logits(self, logit_x: np.ndarray) -> np.ndarray:
        x = np.asarray(logit_x, dtype=float) / float(self.T)
        # stable sigmoid
        return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def apply_calibration(
    y_val: np.ndarray,
    p_val: np.ndarray,
    p_test: np.ndarray,
    method: str = "isotonic",
    logit_val: Optional[np.ndarray] = None,
    logit_test: Optional[np.ndarray] = None,
):
    method = method.lower()
    if method == "platt":
        cal = PlattCalibrator.fit(y_val, p_val)
        return cal.predict(p_test), cal
    if method == "isotonic":
        cal = IsotonicCalibrator.fit(y_val, p_val)
        return cal.predict(p_test), cal
    if method in {"temp", "temperature"}:
        if logit_val is None or logit_test is None:
            raise ValueError("Temperature scaling requires logits (val and test).")
        cal = TemperatureCalibrator.fit_from_logits(y_val, logit_val)
        return cal.predict_from_logits(logit_test), cal
    raise ValueError(f"Unknown calibration method: {method}")
