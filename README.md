# adaptive-prs-ehr-gating

Code package for the paper:

**Adaptive gating of polygenic risk scores with electronic health records for 5-year cardiovascular disease risk prediction in the UK Biobank**

## Overview

This repository contains the reproducible modeling and analysis pipeline used for multimodal 5-year cardiovascular disease risk prediction from:

- structured EHR features
- 11 UK Biobank Standard PRS components
- fixed train/validation/test splits

Included components:

- logistic-regression baselines
- early-fusion and residual-PRS neural baselines
- two-expert gating model
- seed-wise training and prediction export
- post-hoc calibration and ensemble evaluation
- top-k lift, bootstrap, and decision-curve analysis
- SHAP and PRS integrated-gradients interpretation
- endpoint-specific utilities for MI/stroke and HF analyses

## Data Availability

UK Biobank data are controlled-access and cannot be redistributed in this repository.

This package does **not** include:

- raw UK Biobank tables
- participant identifiers or participant-level labels
- derived patient-level EHR/PRS tables
- train/validation/test ID files
- prediction CSVs
- model checkpoints

You must generate or obtain the required controlled-access derived inputs under your own approved UK Biobank access.

## Expected Inputs

The main configuration expects:

- an EHR feature table with `eid`, the binary label column, and numeric predictor columns
- a PRS table with `eid` and the 11 PRS columns
- split CSVs with `seed{0..9}_train_eids_labels.csv`, `seed{0..9}_val_eids_labels.csv`, and `test_eids_labels.csv`

PRS columns used in the paper:

- `p26227`
- `p26223`
- `p26248`
- `p26212`
- `p26244`
- `p26250`
- `p26242`
- `p26285`
- `p26216`
- `p26238`
- `p26289`

See `configs/` and `data/README.md` for schema notes.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Main Pipeline

1. Validate controlled-access inputs

```bash
python scripts/01_preprocess.py --config configs/default.yaml
```

2. Train logistic-regression baselines

```bash
python scripts/02_train_baselines.py --config configs/default.yaml --seeds 0 1 2 3 4 5 6 7 8 9
```

3. Train neural multimodal models

```bash
python scripts/03_train_neural_models.py --config configs/default.yaml --torch-models EARLY_FUSION RESIDUAL_PRS GATING_2EXPERT
```

4. Seed-wise calibration and ensemble comparison

```bash
python scripts/04_calibrate_and_ensemble.py --config configs/default.yaml --model-a LR_EHR_PRS_concat --model-b GATING_2EXPERT --cal-method isotonic --n-bootstrap 5000
```

5. Decision-value evaluation

```bash
python scripts/05_evaluate.py --config configs/default.yaml --model-a LR_EHR_PRS_concat --model-b GATING_2EXPERT
```

6. Interpretation

```bash
python scripts/06_interpret.py --config configs/default.yaml --seed 0 --seeds 0 1 2 3 4 5 6 7 8 9
```

7. Aggregate manuscript tables

```bash
python scripts/07_make_tables.py --config configs/default.yaml
```

8. Endpoint-specific derived datasets

```bash
python scripts/08_endpoint_analysis.py \
  --ehr-source /path/to/ukbiobank/derived/ehr/ehr_prs_preprocessed.csv \
  --label-source /path/to/ukbiobank/derived/labels/cvd_master_labels.csv \
  --splits-dir /path/to/ukbiobank/derived/splits \
  --out-root derived_data/endpoints
```

## Additional Scripts

- `scripts/09_single_prs_ablation.py`: LR_EHR plus one PRS at a time
- `scripts/10_tree_baseline.py`: HistGradientBoosting baseline
- `scripts/11_compare_calibrators.py`: raw vs isotonic vs Platt vs temperature summaries
- `scripts/12_high_risk_refinement.py`: within-risk-stratum PRS refinement analysis
- `scripts/13_endpoint_sex_age.py`: endpoint-specific sex/age subgroup analysis
- `scripts/14_endpoint_summary.py`: endpoint-specific result aggregation

## Reproducibility Notes

- Seeds: `0` through `9`
- Test set: fixed held-out test cohort shared across seeds
- Calibration: fit on each seed's validation predictions, then applied to that seed's test predictions
- Ensemble evaluation: average seed-wise test predictions after optional calibration
- Main manuscript calibration setting: isotonic regression

## Repository Layout

- `src/gated_prs/`: reusable package code
- `scripts/`: executable entry points
- `configs/`: placeholder YAML configs with no private paths
- `data/`: documentation for expected controlled-access inputs
- `outputs/`: documentation for generated outputs
- `docs/`: pipeline notes and manuscript mapping

