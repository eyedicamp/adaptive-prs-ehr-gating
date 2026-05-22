from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class TabDataset(Dataset):
    def __init__(self, X_ehr: np.ndarray, X_prs: np.ndarray, y: np.ndarray, eids: np.ndarray):
        assert len(X_ehr) == len(X_prs) == len(y) == len(eids)
        self.X_ehr = X_ehr.astype(np.float32)
        self.X_prs = X_prs.astype(np.float32)
        self.y = y.astype(np.float32)
        self.eids = eids.astype(np.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X_ehr[idx]),
            torch.from_numpy(self.X_prs[idx]),
            torch.tensor(self.y[idx], dtype=torch.float32),
            torch.tensor(self.eids[idx], dtype=torch.long),
        )
