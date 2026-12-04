# Phase 6 — Explainability and Model Interpretation

## 1. Scope

This phase examines the temporal anomaly scores produced by the LSTM
Predictor and LSTM Autoencoder, compares their channel-level performance,
and creates visual evidence for model interpretation.

The analysis uses 81 labelled telemetry channels. T-10 is scored by the
pipeline but has no ground-truth label and is excluded from labelled
performance metrics.

## 2. Temporal explanation: D-4

The D-4 temporal figure combines:
- Original telemetry and the labelled anomaly interval.
- LSTM Predictor pointwise squared-error scores and validation threshold.
- LSTM Autoencoder reconstruction-error scores and validation threshold.
- Independent pointwise prediction tracks compared with ground truth.

D-4 contains 3,248 labelled anomalous
timestamps, all classified as point anomalies in the available mask.

| Model | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| LSTM Predictor | 0.999691 | 0.996305 | 0.997995 | 3236 | 1 | 12 |
| LSTM Autoencoder | 0.405999 | 0.995998 | 0.576854 | 3235 | 4733 | 13 |

The D-4 Predictor is highly selective on this channel. The Autoencoder
detects nearly the same number of anomalous timestamps but also flags
many normal timestamps. This is a channel-specific result and must not
be generalized to every telemetry channel.

## 3. Cross-channel performance

The cross-channel comparison covers all 81 labelled channels.

| Measure | LSTM Predictor | LSTM Autoencoder |
|---|---:|---:|
| Micro precision | 0.455786 | 0.380853 |
| Micro recall | 0.428112 | 0.401581 |
| Micro F1 | 0.441516 | 0.390943 |
| Macro precision | 0.425240 | 0.400791 |
| Macro recall | 0.273317 | 0.288449 |
| Macro F1 | 0.207570 | 0.211780 |

Per-channel F1 comparison:
- Predictor wins: 30
- Autoencoder wins: 38
- Ties: 13

The Predictor has the higher pooled micro F1. The Autoencoder has a
slightly higher macro F1. The per-channel results show that neither
architecture consistently dominates.

## 4. Interpretation and limitations

1. The temporal squared-error curves show when a model's prediction or
   reconstruction error rises relative to its validation-derived threshold.
2. The channel comparison shows variation in detection performance across
   telemetry channels.
3. These figures do not identify causal physical mechanisms or prove
   which telemetry features caused an anomaly.
4. The threshold quantile is fixed at 0.995 and calibrated using
   validation scores, not selected using test labels.
5. Validation score distributions may themselves contain unlabelled
   anomalies. Per-channel thresholds can also be unstable when validation
   samples are short or highly correlated.
6. The D-4 example is illustrative, not representative evidence for all
   channels.
7. Results are pointwise anomaly-detection metrics; they do not by
   themselves establish event-level detection quality or operational
   spacecraft readiness.

## 5. Generated figures and outputs

- `reports/figures/d-4_temporal_explanation.png`
- `reports/figures/cross_channel_model_f1.png`
- `reports/explainability/d-4_temporal_explanations.csv`
- `data/processed/deep_learning/deep_learning_channel_metrics.csv`
- `data/processed/deep_learning/deep_learning_overall_metrics.csv`

## 6. Conclusion

The LSTM Predictor provides stronger pooled pointwise F1 in this
experiment, while the LSTM Autoencoder has a small advantage in average
per-channel F1. Considerable channel-to-channel variation remains.
Both models should therefore be presented as experimental anomaly
detectors with documented limitations, rather than as universally
reliable spacecraft fault detectors.
