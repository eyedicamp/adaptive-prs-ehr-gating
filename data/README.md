# Data Notes

This repository does not contain UK Biobank raw data or derived participant-level tables.

## Required Controlled-Access Inputs

At minimum, the modeling pipeline expects:

- `ehr_csv`
  - one row per participant
  - includes `eid`
  - includes a binary label column such as `label_ascvd_5y`
  - includes numeric EHR predictors used by the model
- `multi_prs_csv`
  - one row per participant
  - includes `eid`
  - includes the 11 PRS columns listed in `configs/default.yaml`
- `splits_dir`
  - `seed{0..9}_train_eids_labels.csv`
  - `seed{0..9}_val_eids_labels.csv`
  - `test_eids_labels.csv`

## High-Level Schema

EHR table:

- identifier: `eid`
- label: one of `label_ascvd_5y`, `label_mi_stroke_5y`, or `label_hf_5y`
- predictors: demographics, anthropometrics, vitals, laboratory markers, smoking/history encodings, and other structured EHR features

PRS table:

- identifier: `eid`
- PRS fields:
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

Split tables:

- `eid`
- label column compatible with the configured task

## Privacy

Do not commit:

- participant IDs
- event dates
- row-level labels
- prediction files
- derived endpoint tables
- train/validation/test participant lists

