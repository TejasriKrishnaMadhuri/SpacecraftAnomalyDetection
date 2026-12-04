# Phase 5 — Deep Learning Models and Evaluation

## 1. Objective

This phase implements and evaluates two recurrent neural-network approaches for spacecraft telemetry anomaly scoring:

- LSTM Predictor: predicts the next telemetry value from the preceding sequence.
- LSTM Autoencoder: reconstructs the telemetry sequence and uses reconstruction error as an anomaly score.

The experiments use the NASA SMAP/MSL telemetry benchmark. The original telemetry arrays and anomaly annotations are retained.

## 2. Environment

- Runtime: WSL2, Python 3.14.4
- PyTorch: 2.15.0+cpu
- Device: CPU; CUDA was unavailable
- Input: one telemetry feature per channel
- Sequence window: 64 timesteps
- Training window stride: 16
- Hidden dimension: 16

The CPU-only setup was selected to fit the available hardware. Model forward and backward passes were checked before training.

## 3. Data preparation

The 82 training channels were split chronologically:

- First 70%: training segment
- Final 30%: validation segment

Windows were generated independently within each segment so that a window did not cross the chronological split boundary.

The prepared dataset contains:
- 8,312 training windows
- 3,410 validation windows
- 82 channels represented

Normalization parameters were fitted using each channel's training segment only. The centre is the training median. Scale selection uses MAD where available, then IQR/1.349, standard deviation, or a constant-channel fallback. A scale floor of 0.05 limits extreme amplification from very small scales.

No telemetry values were clipped or removed. This preserves potentially meaningful extreme observations, including extreme values that occur within labelled anomaly intervals.

## 4. Model architectures and training

Both models use an LSTM hidden dimension of 16.

### LSTM Predictor

The model receives the first 63 values of each 64-timestep window and predicts the next 63 values. Prediction errors are aligned to the corresponding target timesteps.

### LSTM Autoencoder

The model receives all 64 values and reconstructs the same sequence. Reconstruction errors are aligned to the original timesteps.

### Training configuration

- Optimizer: Adam
- Learning rate: 0.001
- Loss: mean squared error
- Batch size: 64
- Maximum epochs: 15
- Early-stopping patience: 3
- Gradient clipping: 1.0
- Random seed: 42

Best recorded validation losses:
- LSTM Predictor: 5.740631
- LSTM Autoencoder: 0.870864

These losses belong to different prediction tasks and should not be compared as if they were the same measure of anomaly-detection quality.

## 5. Test scoring and threshold calibration

The trained models were applied to sliding windows over each test channel. Squared prediction or reconstruction errors were aggregated at each timestep by averaging the errors from windows covering that timestep.

- Predictor scores are aligned to the next timestep.
- Autoencoder scores are aligned to the reconstructed timestep.
- Per-channel thresholds are calibrated from the 99.5th percentile of validation scores.
- Test labels are used for evaluation, not for selecting thresholds.

The evaluation produced scores for all 82 test channels. Of these, 81 have labelled anomaly annotations; T-10 has telemetry files but no label record and is therefore scored but excluded from labelled performance metrics.

## 6. Held-out test results

The evaluation covered 81 labelled channels.

| Metric | LSTM Predictor | LSTM Autoencoder |
|---|---:|---:|
| Evaluated points | 509,474 | 509,555 |
| True positives | 27,287 | 25,596 |
| False positives | 32,581 | 41,611 |
| False negatives | 36,451 | 38,142 |
| True negatives | 413,155 | 404,206 |
| Micro precision | 0.455786 | 0.380853 |
| Micro recall | 0.428112 | 0.401581 |
| Micro F1 | 0.441516 | 0.390943 |
| Macro precision | 0.425240 | 0.400791 |
| Macro recall | 0.273317 | 0.288449 |
| Macro F1 | 0.207570 | 0.211780 |

The Predictor has the higher micro F1 and the Autoencoder has a slightly higher macro F1. Micro metrics aggregate all evaluated points, while macro metrics give each labelled channel equal weight. Neither model dominates on every metric.

## 7. Interpretation and limitations

1. The validation suffix is used for threshold calibration. It may contain anomalous behaviour because test annotation intervals are not used to label or filter the training telemetry.
2. The 99.5th-percentile threshold is an experimental fixed rule, not a guarantee of an optimal operating point.
3. Per-channel validation sequences can be short, and densely overlapping validation windows produce correlated scores. Quantile estimates can therefore be unstable for some channels.
4. The scale floor of 0.05 is a practical numerical-stability choice. It should be disclosed and investigated in future sensitivity experiments.
5. The models use only the telemetry column, not the command-feature columns.
6. The pointwise evaluation does not implement the original Telemanom event-adjustment or dynamic-thresholding procedure. Results should not be presented as a reproduction of the original paper's reported performance.
7. The benchmark contains both point and contextual anomaly annotations. A pointwise threshold may not capture all contextual anomaly patterns.
8. T-10 is scored but has no ground-truth annotation and is excluded from labelled metrics.
9. These results are experimental benchmark results, not evidence of deployment readiness for operational spacecraft monitoring.

## 8. Artifacts

- `src/models/audit_deep_learning_environment.py`
- `src/models/audit_deep_learning_runtime.py`
- `src/models/audit_training_windows.py`
- `src/models/prepare_deep_learning_windows.py`
- `src/models/train_deep_learning_models.py`
- `src/models/evaluate_deep_learning.py`
- `data/processed/deep_learning/train_windows.npz`
- `data/processed/deep_learning/normalization_metadata.csv`
- `data/processed/deep_learning/deep_learning_channel_metrics.csv`
- `data/processed/deep_learning/deep_learning_overall_metrics.csv`
- `data/processed/deep_learning/test_scores/`
- `models/deep_learning/lstm_predictor.pt`
- `models/deep_learning/lstm_autoencoder.pt`
- `models/deep_learning/training_history.csv`

## 9. Phase conclusion

Both recurrent models trained successfully and completed test scoring. The evaluation generated 82 per-channel score files and metrics for 81 labelled channels. The final artifact-integrity audit must pass before this phase is marked complete.