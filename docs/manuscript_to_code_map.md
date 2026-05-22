# Manuscript To Code Map

## Main Composite ASCVD Analysis

- Data validation and input checks: `scripts/01_preprocess.py`
- Logistic-regression baselines: `scripts/02_train_baselines.py`
- Early fusion, residual PRS, and two-expert gating: `scripts/03_train_neural_models.py`
- Seed-wise isotonic calibration and ensemble comparison: `scripts/04_calibrate_and_ensemble.py`
- Top-k lift and decision-curve analysis: `scripts/05_evaluate.py`
- SHAP, gate-weight analysis, and PRS integrated gradients: `scripts/06_interpret.py`
- Aggregate seed summaries for manuscript tables: `scripts/07_make_tables.py`

## Appendix / Sensitivity Analyses

- Endpoint-specific MI/stroke and HF dataset derivation: `scripts/08_endpoint_analysis.py`
- Single-PRS ablation: `scripts/09_single_prs_ablation.py`
- Tree-based baseline: `scripts/10_tree_baseline.py`
- Calibrator sensitivity: `scripts/11_compare_calibrators.py`
- High-risk refinement within EHR strata: `scripts/12_high_risk_refinement.py`
- Endpoint sex/age subgroup analysis: `scripts/13_endpoint_sex_age.py`
- Endpoint result aggregation: `scripts/14_endpoint_summary.py`

## Package Modules

- `src/gated_prs/data/`: table loading, split handling, preprocessing, endpoint helpers
- `src/gated_prs/models/`: logistic regression and neural fusion models
- `src/gated_prs/train/`: training loops, prediction export, seed runners
- `src/gated_prs/eval/`: metrics, calibration, bootstrap, ensembling, top-k, DCA
- `src/gated_prs/interpret/`: SHAP, gate-weight, decomposition, integrated gradients
- `src/gated_prs/utils/`: config-adjacent utilities, paths, logging, seeds, labels

