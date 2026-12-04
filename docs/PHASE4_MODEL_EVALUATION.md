# Phase 4 — Statistical Analysis and Machine Learning

## 1. Scope

Phase 4 evaluated three unsupervised spacecraft telemetry anomaly detectors:

1. Robust Z-Score
2. Local Median Residual
3. Isolation Forest

All three detectors were evaluated on the same 81 labelled telemetry channels using the prepared anomaly masks.

## 2. Experimental results

| Detector | Micro Precision | Micro Recall | Micro F1 | Macro F1 |
|---|---:|---:|---:|---:|
| Robust Z-Score | 0.315004 | 0.368132 | 0.339502 | 0.192944 |
| Local Median | 0.242930 | 0.049060 | 0.081634 | 0.086213 |
| Isolation Forest | 0.147031 | 0.058740 | 0.083944 | 0.060444 |

Robust Z-Score achieved the strongest aggregate micro and macro F1 among the three tested detectors.

It is selected as the statistical baseline for subsequent experiments, not as a final production-quality detector.

## 3. Detector methodology

### Robust Z-Score

- Training telemetry determines the channel centre and scale.
- Median absolute deviation is preferred.
- IQR and standard deviation are fallback scale estimates.
- A training-score quantile of 0.995 determines the threshold.
- The detector evaluates absolute deviations on test telemetry.

### Local Median Residual

- Uses a median-filter window of 31 observations.
- Scores absolute residuals from the local median.
- Uses a 0.995 training-residual quantile for threshold calibration.
- The symmetric median filter uses past and future observations. This is an offline detector, not a causal real-time detector.

### Isolation Forest

- Uses raw telemetry and absolute first differences.
- Uses 200 trees, max_samples 256, contamination='auto', and random_state 42.
- The threshold is the 0.995 quantile of training scores.
- The reported threshold is calibrated on training scores produced by the fitted model. This is an in-sample calibration limitation.

## 4. Numerical stability investigation

Sixteen channels have exactly constant training telemetry.

The corrected implementation explicitly identifies these channels as CONSTANT rather than treating floating-point standard-deviation noise as a valid scale.

The corrected implementation produced the same aggregate predictions and metrics as the original implementation:

- Micro F1: 0.339502
- False positives: 51,024
- False negatives: 40,274

This correction improves numerical classification but does not improve detector performance.

## 5. Constant-channel tolerance sensitivity

A separate diagnostic experiment tested absolute-deviation tolerances of 0, 0.001, 0.005, 0.01, 0.02, and 0.05 across the 16 constant-training channels.

The observed aggregate F1 values were:

| Tolerance | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.000 | 0.277015 | 0.887636 | 0.422253 |
| 0.001 | 0.314739 | 0.871086 | 0.462403 |
| 0.005 | 0.580537 | 0.857618 | 0.692386 |
| 0.010 | 0.580705 | 0.857537 | 0.692479 |
| 0.020 | 0.581211 | 0.857294 | 0.692759 |
| 0.050 | 0.582519 | 0.856482 | 0.693422 |

These are exploratory test-label-informed sensitivity results. They must not be presented as unbiased final test performance or used to select a final threshold without independent calibration.

No tolerance from this experiment is adopted as a validated production threshold.

## 6. Model selection decision

Robust Z-Score is retained as the primary statistical baseline because it achieved the strongest overall performance among the three evaluated methods.

Local Median and Isolation Forest remain comparison baselines because they perform differently across individual channels.

The results also show substantial variation between channels. The micro F1 score should therefore not be interpreted as uniform performance across the entire dataset.

## 7. Limitations

- The benchmark contains labelled anomaly intervals, but the detectors are unsupervised.
- Thresholds are calibrated using training data.
- The Isolation Forest threshold uses in-sample training scores.
- The Local Median detector is non-causal.
- Constant and near-constant channels require special handling.
- The tolerance sensitivity analysis is exploratory and uses test labels for evaluation.
- Pointwise evaluation does not fully capture event-level anomaly detection quality.
- No deep-learning model has yet been evaluated in this phase.

## 8. Phase 4 outputs

Key experimental artifacts are stored in `data/interim/`:

- `baseline_robust_zscore_metrics.csv`
- `baseline_robust_zscore_corrected_metrics.csv`
- `baseline_local_median_metrics.csv`
- `baseline_isolation_forest_metrics.csv`
- `three_detector_comparison.csv`
- `three_detector_channel_winners.csv`
- `constant_channel_error_analysis.csv`
- `constant_channel_tolerance_sensitivity.csv`
- `phase4_evaluation_artifact_inventory.csv`

## 9. Conclusion

Phase 4 established and compared three statistical and machine-learning anomaly detection baselines. Robust Z-Score was selected as the primary statistical reference for subsequent deep-learning comparisons.

The findings, numerical-stability limitations, and experimental caveats are documented to preserve reproducibility and prevent overstatement of performance.