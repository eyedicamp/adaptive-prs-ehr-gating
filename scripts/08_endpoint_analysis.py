#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from gated_prs.data.endpoints import (
    make_endpoint_label_table,
    write_endpoint_ehr_table,
    write_endpoint_splits,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create endpoint-specific controlled-access input tables for MI/stroke and HF analyses."
    )
    parser.add_argument("--ehr-source", type=str, required=True)
    parser.add_argument("--label-source", type=str, required=True)
    parser.add_argument("--splits-dir", type=str, required=True)
    parser.add_argument("--out-root", type=str, default="derived_data/endpoints")
    return parser.parse_args()


def main():
    args = parse_args()
    out_root = (ROOT / args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    labels = make_endpoint_label_table(args.label_source)
    labels.to_csv(out_root / "endpoint_labels_master.csv", index=False)

    endpoint_map = {
        "mi_stroke": "label_mi_stroke_5y",
        "hf": "label_hf_5y",
    }

    cohort_rows = []
    for endpoint_name, endpoint_label in endpoint_map.items():
        endpoint_dir = out_root / endpoint_name
        endpoint_dir.mkdir(parents=True, exist_ok=True)

        ehr_path = write_endpoint_ehr_table(args.ehr_source, labels, endpoint_label, endpoint_dir)
        split_summary = write_endpoint_splits(args.splits_dir, labels, endpoint_label, endpoint_dir)

        cohort_rows.append(
            {
                "endpoint": endpoint_name,
                "label_col": endpoint_label,
                "n_total": int(len(labels)),
                "positives_total": int(labels[endpoint_label].sum()),
                "pos_rate_total": float(labels[endpoint_label].mean()),
                "ehr_csv": str(ehr_path),
                "splits_dir": str(endpoint_dir / "splits"),
                "test_positives": int(
                    split_summary.loc[
                        split_summary["file"] == "test_eids_labels.csv", "positives"
                    ].iloc[0]
                ),
            }
        )

    pd.DataFrame(cohort_rows).to_csv(out_root / "endpoint_cohort_summary.csv", index=False)
    print(
        "Saved endpoint-specific derived inputs. "
        "These outputs are participant-level UK Biobank derivatives and should not be committed."
    )
    print(out_root)


if __name__ == "__main__":
    main()
