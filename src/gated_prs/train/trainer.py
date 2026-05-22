from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..eval.metrics import safe_auc, safe_auprc


@dataclass
class TrainResult:
    best_state_dict: Dict
    history: Dict[str, list]


def get_device(use_cuda: bool = True) -> torch.device:
    if use_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_eids, all_y, all_logit = [], [], []
    extra = {}
    for x_ehr, x_prs, y, eids in loader:
        x_ehr = x_ehr.to(device)
        x_prs = x_prs.to(device)
        logit, info = model(x_ehr, x_prs)
        all_logit.append(logit.detach().cpu().numpy())
        all_y.append(y.numpy())
        all_eids.append(eids.numpy())
        # optional gate weights / expert logits
        if isinstance(info, dict):
            for key in ["w_prs", "logit_ehr", "logit_prs"]:
                if key in info:
                    extra.setdefault(key, []).append(info[key].detach().cpu().numpy())
    out = {
        "eid": np.concatenate(all_eids),
        "y_true": np.concatenate(all_y).astype(int),
        "logit": np.concatenate(all_logit).astype(float),
    }
    for key, chunks in extra.items():
        out[key] = np.concatenate(chunks).astype(float)
    return out


def train_binary_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 50,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    patience: int = 8,
    fp16: bool = False,
    monitor: str = "AUROC",
) -> TrainResult:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # pos_weight for class imbalance
    # estimate from train loader labels
    y_train = []
    for _, _, y, _ in train_loader:
        y_train.append(y.numpy())
    y_train = np.concatenate(y_train).astype(int)
    pos = y_train.sum()
    neg = len(y_train) - pos
    pos_weight = torch.tensor([neg / max(pos, 1)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    scaler = torch.cuda.amp.GradScaler(enabled=fp16 and device.type == "cuda")

    best = -np.inf
    best_state = None
    bad = 0
    history = {"train_loss": [], "val_AUROC": [], "val_AUPRC": []}

    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        pbar = tqdm(train_loader, desc=f"epoch {ep}/{epochs}", leave=False)
        for x_ehr, x_prs, y, _ in pbar:
            x_ehr = x_ehr.to(device)
            x_prs = x_prs.to(device)
            y = y.to(device)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=fp16 and device.type == "cuda"):
                logit, _ = model(x_ehr, x_prs)
                loss = criterion(logit, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            losses.append(loss.detach().cpu().item())
            pbar.set_postfix(loss=float(np.mean(losses)))

        history["train_loss"].append(float(np.mean(losses)))

        # validate
        val_out = predict_logits(model, val_loader, device)
        p_val = 1.0 / (1.0 + np.exp(-np.clip(val_out["logit"], -50, 50)))
        auroc = safe_auc(val_out["y_true"], p_val)
        auprc = safe_auprc(val_out["y_true"], p_val)
        history["val_AUROC"].append(auroc)
        history["val_AUPRC"].append(auprc)

        score = auroc if monitor.upper() == "AUROC" else auprc
        if score > best + 1e-6:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    return TrainResult(best_state_dict=best_state, history=history)
