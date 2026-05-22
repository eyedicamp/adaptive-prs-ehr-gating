#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from gated_prs.config import load_config
from gated_prs.utils.paths import find_project_root, RunPaths
from gated_prs.eval.decision import dca_table
from gated_prs.eval.ensemble import build_ensemble
from gated_prs.eval.topk import topk_table


def parse_args():
    p = argparse.ArgumentParser(description="Top-k lift and Decision Curve Analysis for ensemble models.")
    p.add_argument("--config", type=str, default="configs/default.yaml", help="Path to config YAML.")
    p.add_argument("--run-name", type=str, default=None, help="Override run_name in config.")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="Seeds to ensemble (default: config.training.seeds).")
    p.add_argument("--merge-how", type=str, default="inner", choices=["inner", "outer"], help="Merge strategy across seeds.")
    p.add_argument("--model-a", type=str, default="LR_EHR_PRS_concat", help="Model A name.")
    p.add_argument("--model-b", type=str, default="GATING_2EXPERT", help="Model B name.")
    p.add_argument("--thresholds", type=float, nargs="+", default=None, help="Decision thresholds (net benefit). Default: 0.005~0.2 step 0.005.")
    return p.parse_args()

def main():
    args = parse_args()
    root = find_project_root(Path.cwd())
    cfg = load_config(args.config)
    if args.run_name:
        cfg.run_name = args.run_name
    seeds = list(args.seeds) if args.seeds is not None else list(cfg.training.seeds)
    paths = RunPaths.from_root(root, cfg.run_name)

    # thresholds for DCA
    if args.thresholds is None:
        thresholds = [x / 1000.0 for x in range(5, 201, 5)]  # 0.005~0.2
    else:
        thresholds = args.thresholds

    # ensemble raw test preds
    eid_a, y_a, p_a, _, _ = build_ensemble(
        preds_dir=paths.preds_dir,
        split="test",
        model=args.model_a,
        seeds=seeds,
        need_logit=False,
        merge_how=args.merge_how,
    )
    eid_b, y_b, p_b, _, _ = build_ensemble(
        preds_dir=paths.preds_dir,
        split="test",
        model=args.model_b,
        seeds=seeds,
        need_logit=False,
        merge_how=args.merge_how,
    )
    # align cohorts
    df_a = pd.DataFrame({"eid": eid_a, "y_true": y_a, "p_a": p_a})
    df_b = pd.DataFrame({"eid": eid_b, "y_true": y_b, "p_b": p_b})
    df = df_a.merge(df_b, on=["eid", "y_true"], how="inner").sort_values("eid").reset_index(drop=True)
    y = df["y_true"].to_numpy(int)
    p_a = df["p_a"].to_numpy(float)
    p_b = df["p_b"].to_numpy(float)

    out_dir = paths.run_dir / "decision"
    out_dir.mkdir(parents=True, exist_ok=True)

    # top-k lift
    topk_pcts = cfg.eval.topk_percents
    tA = topk_table(y, p_a, topk_pcts, tag=args.model_a)
    tB = topk_table(y, p_b, topk_pcts, tag=args.model_b)
    topk = tA.merge(tB, on="k_percent", suffixes=("_A", "_B"))
    for col in ["tp_in_top", "event_rate_in_top", "recall_at_top", "lift_vs_base"]:
        topk[f"d_{col}(B-A)"] = topk[f"{col}_B"] - topk[f"{col}_A"]
    topk.to_csv(out_dir / "topk_lift.csv", index=False)

    # DCA
    dA = dca_table(y, p_a, thresholds)
    dA["model"] = args.model_a
    dB = dca_table(y, p_b, thresholds)
    dB["model"] = args.model_b
    dca = pd.concat([dA, dB], ignore_index=True)
    dca.to_csv(out_dir / "dca.csv", index=False)

    # plot DCA
    plt.figure(figsize=(7,4))
    for name, df_m in dca.groupby("model"):
        plt.plot(df_m["threshold"], df_m["net_benefit"], label=name)
    # treat-all and treat-none
    treat_all = []
    for t in thresholds:
        weight = t/(1-t)
        treat_all.append(y.mean() - weight*(1-y.mean()))
    plt.plot(thresholds, treat_all, linestyle="--", color="gray", label="treat-all")
    plt.axhline(0, color="black", linestyle=":")
    plt.xlabel("threshold probability")
    plt.ylabel("net benefit")
    plt.title("Decision Curve Analysis (test ensemble)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "dca.png", dpi=200)
    plt.close()

    print("Saved top-k and DCA to", out_dir)


if __name__ == "__main__":
    main()
