# Pipeline Overview

1. Start from controlled-access derived EHR and PRS tables plus fixed split files.
2. Train seed-wise baselines and neural multimodal models.
3. Save per-seed validation and test predictions.
4. Fit calibration models on each seed's validation predictions.
5. Apply the fitted calibrator to that seed's test predictions.
6. Average seed-wise test predictions to form the ensemble.
7. Evaluate discrimination, calibration, top-k enrichment, bootstrap deltas, and decision curves.
8. Run interpretation analyses for SHAP, PRS reliance weights, and integrated gradients.
9. Optionally derive endpoint-specific datasets for MI/stroke and HF and repeat the same workflow.

