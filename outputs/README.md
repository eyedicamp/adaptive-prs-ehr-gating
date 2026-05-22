# Outputs

Generated outputs are written under:

- `outputs/runs/<run_name>/`

Common contents:

- `metrics_*.csv`: seed-wise model metrics
- `preds/`: validation and test prediction CSVs by seed and model
- `calibration/`: calibration plots and calibrated test predictions
- `decision/`: top-k lift tables and decision-curve outputs
- `figs/`: interpretation figures
- `tables/`: aggregated manuscript-style summary tables
- `subgroup/`: subgroup and robustness summaries

## Important

Prediction CSVs and many intermediate outputs are participant-level derivatives and should remain local.

Only aggregate tables and figures that are safe for public release should be committed after manual review.

