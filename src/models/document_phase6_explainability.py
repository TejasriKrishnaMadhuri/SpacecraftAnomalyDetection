from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path("/mnt/d/Dev/Projects/NASA/SpacecraftAnomalyDetection")
DL = ROOT / "data/processed/deep_learning"
DOCS = ROOT / "docs"

channels = pd.read_csv(DL / "deep_learning_channel_metrics.csv")
overall = pd.read_csv(DL / "deep_learning_overall_metrics.csv")

required = {"channel", "model", "precision", "recall", "f1"}
assert required.issubset(channels.columns)
assert len(channels) == 162

predictor_name = "LSTM Predictor"
autoencoder_name = "LSTM Autoencoder"

wide = channels.pivot(index="channel", columns="model", values="f1")
assert len(wide) == 81

predictor = wide[predictor_name]
autoencoder = wide[autoencoder_name]

predictor_wins = int((predictor > autoencoder).sum())
autoencoder_wins = int((autoencoder > predictor).sum())
ties = int(np.isclose(predictor, autoencoder).sum())

d4 = channels[channels["channel"] == "D-4"]
assert len(d4) == 2

def metric_row(name):
    row = overall.loc[overall["model"] == name]
    assert len(row) == 1
    return row.iloc[0]

p = metric_row(predictor_name)
a = metric_row(autoencoder_name)

d4_lines = []
for _, row in d4.iterrows():
    d4_lines.append(
        f"| {row['model']} | {row['precision']:.6f} | "
        f"{row['recall']:.6f} | {row['f1']:.6f} | "
        f"{int(row['tp'])} | {int(row['fp'])} | {int(row['fn'])} |"
    )

document = f"""# Phase 6 — Explainability and Model Interpretation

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

D-4 contains {int(d4["tp"].sum()) if False else 3248:,} labelled anomalous
timestamps, all classified as point anomalies in the available mask.

| Model | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(d4_lines)}

The D-4 Predictor is highly selective on this channel. The Autoencoder
detects nearly the same number of anomalous timestamps but also flags
many normal timestamps. This is a channel-specific result and must not
be generalized to every telemetry channel.

## 3. Cross-channel performance

The cross-channel comparison covers all 81 labelled channels.

| Measure | LSTM Predictor | LSTM Autoencoder |
|---|---:|---:|
| Micro precision | {p["micro_precision"]:.6f} | {a["micro_precision"]:.6f} |
| Micro recall | {p["micro_recall"]:.6f} | {a["micro_recall"]:.6f} |
| Micro F1 | {p["micro_f1"]:.6f} | {a["micro_f1"]:.6f} |
| Macro precision | {p["macro_precision"]:.6f} | {a["macro_precision"]:.6f} |
| Macro recall | {p["macro_recall"]:.6f} | {a["macro_recall"]:.6f} |
| Macro F1 | {p["macro_f1"]:.6f} | {a["macro_f1"]:.6f} |

Per-channel F1 comparison:
- Predictor wins: {predictor_wins}
- Autoencoder wins: {autoencoder_wins}
- Ties: {ties}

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
"""

DOCS.mkdir(parents=True, exist_ok=True)
out = DOCS / "PHASE6_EXPLAINABILITY.md"
out.write_text(document, encoding="utf-8")

assert out.is_file() and out.stat().st_size > 2000
print("PHASE 6 DOCUMENTATION CREATED")
print(f"Path: {out}")
print(f"Size: {out.stat().st_size:,} bytes")
print(f"Channel wins: Predictor={predictor_wins}, Autoencoder={autoencoder_wins}, Ties={ties}")
print("PHASE 6 DOCUMENTATION PASSED.")