from __future__ import annotations
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


def _get_device(model: torch.nn.Module, preferred: Optional[torch.device] = None) -> torch.device:
    if preferred is not None:
        return preferred
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def integrated_gradients_prs(
    model: torch.nn.Module,
    x_ehr: np.ndarray,
    x_prs: np.ndarray,
    baseline_prs: Optional[np.ndarray] = None,
    steps: int = 64,
    use_final_logit: bool = False,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """
    Captum 없이 PRS 입력에 대한 Integrated Gradients 계산.

    Args:
        model: TwoExpertGating 같이 forward에서 (logit, info) 반환하는 모듈.
               info에 "logit_prs"가 없으면 최종 logit을 대상으로 함.
        x_ehr: (N, d_ehr) numpy array
        x_prs: (N, d_prs) numpy array
        baseline_prs: None이면 0 벡터, 1D면 broadcast, 2D면 샘플별 baseline
        steps: 적분 스텝 수 (클수록 정밀, 느림)
        use_final_logit: True면 최종 logit에 대한 IG, False면 prs expert logit 기준
        device: 강제 디바이스 선택

    Returns:
        attributions: (N, d_prs) numpy array
    """
    model.eval()
    dev = _get_device(model, preferred=device)

    xe = torch.as_tensor(x_ehr, dtype=torch.float32, device=dev)
    xp = torch.as_tensor(x_prs, dtype=torch.float32, device=dev)

    if baseline_prs is None:
        x0 = torch.zeros_like(xp)
    else:
        x0 = torch.as_tensor(baseline_prs, dtype=torch.float32, device=dev)
        if x0.ndim == 1:
            x0 = x0.unsqueeze(0).expand_as(xp)
    assert x0.shape == xp.shape, f"baseline_prs shape {x0.shape} != x_prs shape {xp.shape}"

    alphas = torch.linspace(0.0, 1.0, steps + 1, device=dev)[1:].view(-1, 1)  # skip alpha=0 for stability
    out = []
    for i in range(xp.size(0)):
        xp_i = xp[i : i + 1].repeat(steps, 1)
        xe_i = xe[i : i + 1].repeat(steps, 1)
        x0_i = x0[i : i + 1].repeat(steps, 1)

        scaled = x0_i + alphas * (xp_i - x0_i)
        scaled.requires_grad_(True)

        logit, info = model(xe_i, scaled)
        target = logit
        if not use_final_logit and isinstance(info, dict) and "logit_prs" in info:
            target = info["logit_prs"]

        target_sum = target.sum()
        grads = torch.autograd.grad(target_sum, scaled, retain_graph=False, create_graph=False)[0]
        avg_grad = grads.mean(dim=0)
        ig = (xp_i[0] - x0_i[0]) * avg_grad
        out.append(ig.detach().cpu().numpy())

    return np.stack(out, axis=0)


def aggregate_importance(
    attributions: np.ndarray,
    feature_names: Optional[List[str]] = None,
    use_abs: bool = True,
) -> pd.DataFrame:
    """
    attributions: (N, d) 배열
    Returns DataFrame with columns: feature, importance
    """
    arr = np.asarray(attributions)
    scores = np.abs(arr).mean(axis=0) if use_abs else arr.mean(axis=0)
    if feature_names is None:
        feature_names = [f"f{i}" for i in range(len(scores))]
    df = pd.DataFrame({"feature": feature_names, "importance": scores})
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    return df


def plot_topk_importance(
    importance_df: pd.DataFrame,
    k: int = 20,
    title: str = "Top PRS feature importance (IG)",
    save_path: Optional[str | Path] = None,
):
    topk = importance_df.head(k)
    plt.figure(figsize=(8, max(4, 0.3 * len(topk))))
    plt.barh(topk["feature"][::-1], topk["importance"][::-1])
    plt.xlabel("mean |IG|")
    plt.title(title)
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200)
    return plt.gca()
