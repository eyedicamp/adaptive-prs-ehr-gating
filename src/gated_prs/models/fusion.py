from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import rtdl
except Exception:  # pragma: no cover - optional dependency
    rtdl = None

from .torch_blocks import mlp, MLPHead


class ConcatMLP(nn.Module):
    """Single-branch MLP on concatenated EHR+PRS features."""

    def __init__(self, in_dim: int, hidden: List[int], dropout: float = 0.0):
        super().__init__()
        self.backbone = mlp(in_dim, hidden, dropout=dropout)
        out_dim = hidden[-1] if hidden else in_dim
        self.out = nn.Linear(out_dim, 1)

    def forward(self, x_ehr, x_prs):
        x = torch.cat([x_ehr, x_prs], dim=-1)
        z = self.backbone(x)
        logit = self.out(z).squeeze(-1)
        return logit, {}


class FTTransformerModel(nn.Module):
    """Wrapper around rtdl.FTTransformer for all-numeric features."""

    def __init__(self, in_dim: int, n_blocks: int = 3):
        super().__init__()
        if rtdl is None:
            raise ImportError(
                "FTTransformerModel requires the optional `rtdl` package. "
                "Install it separately if you want to run this baseline."
            )
        # Use rtdl default FTTransformer (all numeric, no categorical).
        self.model = rtdl.FTTransformer.make_default(
            n_num_features=in_dim,
            cat_cardinalities=None,
            n_blocks=n_blocks,
            d_out=1,
        )

    def forward(self, x_ehr, x_prs):
        x = torch.cat([x_ehr, x_prs], dim=-1)
        logit = self.model(x, None).squeeze(-1)
        return logit, {}


class EarlyFusion(nn.Module):
    """Encode EHR and PRS, concat embeddings, predict."""
    def __init__(self, ehr_dim: int, prs_dim: int, ehr_hidden: List[int], prs_hidden: List[int], fusion_hidden: List[int], dropout: float = 0.0):
        super().__init__()
        self.ehr_enc = mlp(ehr_dim, ehr_hidden, dropout=dropout)
        self.prs_enc = mlp(prs_dim, prs_hidden, dropout=dropout)
        ehr_out = ehr_hidden[-1] if ehr_hidden else ehr_dim
        prs_out = prs_hidden[-1] if prs_hidden else prs_dim
        self.fusion = mlp(ehr_out + prs_out, fusion_hidden, dropout=dropout)
        fusion_out = fusion_hidden[-1] if fusion_hidden else (ehr_out + prs_out)
        self.out = nn.Linear(fusion_out, 1)

    def forward(self, x_ehr, x_prs):
        z_e = self.ehr_enc(x_ehr)
        z_p = self.prs_enc(x_prs)
        z = torch.cat([z_e, z_p], dim=-1)
        z = self.fusion(z)
        logit = self.out(z).squeeze(-1)
        return logit, {"z_ehr": z_e, "z_prs": z_p}


class ResidualPRS(nn.Module):
    """logit = logit_ehr + delta(prs)."""
    def __init__(self, ehr_dim: int, prs_dim: int, ehr_hidden: List[int], prs_hidden: List[int], dropout: float = 0.0):
        super().__init__()
        self.ehr = MLPHead(ehr_dim, ehr_hidden, dropout=dropout)
        self.prs = MLPHead(prs_dim, prs_hidden, dropout=dropout)

    def forward(self, x_ehr, x_prs):
        logit_e, z_e = self.ehr(x_ehr)
        logit_p, z_p = self.prs(x_prs)
        logit = logit_e + logit_p
        return logit, {"logit_ehr": logit_e, "logit_prs": logit_p}


class TwoExpertGating(nn.Module):
    """
    Patient-specific gate:
      w = sigmoid(gate_net([z_ehr, z_prs]))
      logit = (1-w)*logit_ehr + w*logit_prs
    This yields per-patient PRS contribution weight `w`.
    """
    def __init__(self, ehr_dim: int, prs_dim: int, ehr_hidden: List[int], prs_hidden: List[int], gate_hidden: List[int], dropout: float = 0.0):
        super().__init__()
        self.ehr = MLPHead(ehr_dim, ehr_hidden, dropout=dropout)
        self.prs = MLPHead(prs_dim, prs_hidden, dropout=dropout)
        ehr_out = ehr_hidden[-1] if ehr_hidden else ehr_dim
        prs_out = prs_hidden[-1] if prs_hidden else prs_dim
        self.gate_net = mlp(ehr_out + prs_out, gate_hidden, dropout=dropout)
        gate_out = gate_hidden[-1] if gate_hidden else (ehr_out + prs_out)
        self.gate_out = nn.Linear(gate_out, 1)

    def forward(self, x_ehr, x_prs):
        logit_e, z_e = self.ehr(x_ehr)
        logit_p, z_p = self.prs(x_prs)
        g = self.gate_net(torch.cat([z_e, z_p], dim=-1))
        w = torch.sigmoid(self.gate_out(g).squeeze(-1))  # (B,)
        logit = (1.0 - w) * logit_e + w * logit_p
        return logit, {"w_prs": w, "logit_ehr": logit_e, "logit_prs": logit_p}
