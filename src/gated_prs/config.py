from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class DataConfig:
    ehr_csv: str
    multi_prs_csv: str
    splits_dir: str
    id_col: str = "eid"
    label_col: str = "label_ascvd_5y"
    prs_cols: List[str] = None
    drop_from_ehr: List[str] = None


@dataclass
class LRConfig:
    max_iter: int = 2000
    C: float = 1.0
    class_weight: str = "balanced"
    solver: str = "saga"
    tol: float = 1e-3


@dataclass
class TorchConfig:
    epochs: int = 50
    batch_size: int = 1024
    lr: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 8
    num_workers: int = 0
    fp16: bool = False

    ehr_hidden: List[int] = None
    prs_hidden: List[int] = None
    fusion_hidden: List[int] = None
    dropout: float = 0.1


@dataclass
class TrainingConfig:
    seeds: List[int]
    use_cuda: bool = True
    lr: LRConfig = field(default_factory=LRConfig)
    torch: TorchConfig = field(default_factory=TorchConfig)


@dataclass
class EvalConfig:
    topk_percents: List[float]
    n_bootstrap: int = 5000
    ece_bins: int = 15


@dataclass
class Config:
    run_name: str
    data: DataConfig
    training: TrainingConfig
    eval: EvalConfig


def load_config(path: str | Path) -> Config:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data = DataConfig(**cfg["data"])
    training = cfg.get("training", {})
    tr = TrainingConfig(
        seeds=training.get("seeds", list(range(10))),
        use_cuda=bool(training.get("use_cuda", True)),
        lr=LRConfig(**training.get("lr", {})),
        torch=TorchConfig(**training.get("torch", {})),
    )
    ev = EvalConfig(**cfg.get("eval", {}))
    return Config(run_name=cfg["run_name"], data=data, training=tr, eval=ev)
