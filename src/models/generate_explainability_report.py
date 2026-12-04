from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/mnt/d/Dev/Projects/NASA/SpacecraftAnomalyDetection")
DL = ROOT / "data/processed/deep_learning"
CHANNEL = "D-4"

with np.load(DL / "test_scores" / f"{CHANNEL}.npz") as data:
    predictor = data["predictor_score"].astype(float)
    autoencoder = data["autoencoder_score"].astype(float)
    predictor_threshold = float(data["predictor_threshold"])
    autoencoder_threshold = float(data["autoencoder_threshold"])

with np.load(ROOT / "data/processed/labels" / f"{CHANNEL}.npz") as data:
    actual = data["is_anomaly"].astype(bool)
    point = data["is_point_anomaly"].astype(bool)
    contextual = data["is_contextual_anomaly"].astype(bool)

raw = np.load(ROOT / "data/raw/test" / f"{CHANNEL}.npy", mmap_mode="r")
telemetry = np.asarray(raw[:, 0], dtype=float)

assert len(predictor) == len(autoencoder) == len(actual) == len(telemetry)
assert np.isfinite(autoencoder).all()
assert np.isfinite(predictor[1:]).all()

predictor_flag = np.isfinite(predictor) & (predictor > predictor_threshold)
autoencoder_flag = autoencoder > autoencoder_threshold
either_flag = predictor_flag | autoencoder_flag
both_flag = predictor_flag & autoencoder_flag

def safe_ratio(a, b):
    return float(a / b) if b else 0.0

def summarize(name, flags, scores, threshold):
    tp = int(np.sum(flags & actual))
    fp = int(np.sum(flags & ~actual))
    fn = int(np.sum(~flags & actual))
    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn)
    f1 = safe_ratio(2 * precision * recall, precision + recall)
    print(f"\n{name}")
    print(f"  Threshold: {threshold:.8f}")
    print(f"  Flagged points: {int(flags.sum())}")
    print(f"  True positives: {tp}")
    print(f"  False positives: {fp}")
    print(f"  False negatives: {fn}")
    print(f"  Precision: {precision:.6f}")
    print(f"  Recall: {recall:.6f}")
    print(f"  F1: {f1:.6f}")
    print(f"  Score/threshold ratio at p99: "
          f"{np.quantile(scores[np.isfinite(scores)], .99) / threshold:.2f}")

print("========== D-4 TEMPORAL EXPLANATION ==========")
print(f"Telemetry timestamps: {len(telemetry)}")
print(f"Labelled anomaly points: {int(actual.sum())}")
print(f"Point anomalies: {int(point.sum())}")
print(f"Contextual anomalies: {int(contextual.sum())}")

summarize("LSTM Predictor", predictor_flag, predictor, predictor_threshold)
summarize("LSTM Autoencoder", autoencoder_flag, autoencoder, autoencoder_threshold)
summarize("Either model flags", either_flag, autoencoder, 0.0)
summarize("Both models agree", both_flag, autoencoder, 0.0)

# Build an interpretable table of the strongest score events.
# Predictor's first timestep is undefined and excluded from ranking.
pred_ratio = predictor / predictor_threshold
ae_ratio = autoencoder / autoencoder_threshold
pred_ratio[~np.isfinite(pred_ratio)] = -np.inf

combined_strength = np.maximum(pred_ratio, ae_ratio)
top_indices = np.argsort(combined_strength)[-25:][::-1]

rows = []
for index in top_indices:
    rows.append({
        "channel": CHANNEL,
        "timestep": int(index),
        "telemetry_value": float(telemetry[index]),
        "predictor_score": float(predictor[index]) if np.isfinite(predictor[index]) else np.nan,
        "predictor_threshold": predictor_threshold,
        "predictor_ratio": float(pred_ratio[index]) if np.isfinite(pred_ratio[index]) else np.nan,
        "autoencoder_score": float(autoencoder[index]),
        "autoencoder_threshold": autoencoder_threshold,
        "autoencoder_ratio": float(ae_ratio[index]),
        "predictor_flag": bool(predictor_flag[index]),
        "autoencoder_flag": bool(autoencoder_flag[index]),
        "model_agreement": bool(both_flag[index]),
        "ground_truth_anomaly": bool(actual[index]),
        "point_anomaly": bool(point[index]),
        "contextual_anomaly": bool(contextual[index]),
    })

out_dir = ROOT / "reports" / "explainability"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / f"{CHANNEL.lower()}_temporal_explanations.csv"
pd.DataFrame(rows).to_csv(out_path, index=False)

print("\n========== TOP TEMPORAL EVIDENCE ==========")
print(pd.DataFrame(rows)[[
    "timestep", "telemetry_value", "predictor_ratio",
    "autoencoder_ratio", "model_agreement",
    "ground_truth_anomaly"
]].to_string(index=False))

print(f"\nSaved: {out_path}")
print("\nTEMPORAL EXPLANATION REPORT GENERATED.")