from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[2]

TRAIN_DIR = ROOT / "data/raw/train"
TEST_DIR = ROOT / "data/raw/test"
LABEL_DIR = ROOT / "data/processed/labels"
OUTPUT_DIR = ROOT / "data/interim"

N_ESTIMATORS = 200
MAX_SAMPLES = 256
TRAIN_QUANTILE = 0.995
RANDOM_STATE = 42
SCALE_FLOOR = 1e-6

results = []

total_tp = 0
total_fp = 0
total_fn = 0

print("========== ISOLATION FOREST DETECTOR ==========")
print("Estimators:", N_ESTIMATORS)
print("Maximum samples per tree:", MAX_SAMPLES)
print("Threshold quantile:", TRAIN_QUANTILE)
print("Threshold calibration: training scores only")
print("Features: telemetry value + absolute first difference")

for train_path in sorted(TRAIN_DIR.glob("*.npy")):
    channel = train_path.stem
    test_path = TEST_DIR / f"{channel}.npy"
    label_path = LABEL_DIR / f"{channel}.npz"

    if not label_path.exists():
        continue

    train_array = np.load(
        train_path, mmap_mode="r", allow_pickle=False
    )
    test_array = np.load(
        test_path, mmap_mode="r", allow_pickle=False
    )

    train = np.asarray(train_array[:, 0], dtype=np.float64)
    test = np.asarray(test_array[:, 0], dtype=np.float64)

    # Build two features using only the telemetry signal.
    train_change = np.abs(np.diff(train, prepend=train[0]))
    test_change = np.abs(np.diff(test, prepend=test[0]))

    train_features = np.column_stack((train, train_change))
    test_features = np.column_stack((test, test_change))

    # Fit feature normalisation parameters on training data only.
    center = np.median(train_features, axis=0)

    q25 = np.percentile(train_features, 25, axis=0)
    q75 = np.percentile(train_features, 75, axis=0)
    iqr_scale = (q75 - q25) / 1.349

    std_scale = np.std(train_features, axis=0)

    scale = np.maximum(iqr_scale, std_scale)
    scale = np.maximum(scale, SCALE_FLOOR)

    train_scaled = (train_features - center) / scale
    test_scaled = (test_features - center) / scale

    model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        max_samples=min(MAX_SAMPLES, len(train_scaled)),
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(train_scaled)

    # Lower sklearn scores indicate more anomalous observations.
    # Negate scores so larger values represent greater anomaly.
    train_scores = -model.score_samples(train_scaled)
    test_scores = -model.score_samples(test_scaled)

    # Calibrate threshold using training scores only.
    threshold = float(
        np.quantile(train_scores, TRAIN_QUANTILE)
    )

    predictions = test_scores > threshold

    with np.load(label_path, allow_pickle=False) as labels:
        actual = labels["is_anomaly"].astype(bool)

    assert len(actual) == len(predictions), (
        f"Test/label length mismatch for {channel}"
    )

    tp = int(np.count_nonzero(predictions & actual))
    fp = int(np.count_nonzero(predictions & ~actual))
    fn = int(np.count_nonzero(~predictions & actual))
    tn = int(np.count_nonzero(~predictions & ~actual))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    results.append({
        "channel": channel,
        "threshold": threshold,
        "train_score_median": float(np.median(train_scores)),
        "train_score_q99": float(np.quantile(train_scores, 0.99)),
        "test_score_median": float(np.median(test_scores)),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predicted_anomaly_steps": int(predictions.sum()),
        "actual_anomaly_steps": int(actual.sum()),
    })

    total_tp += tp
    total_fp += fp
    total_fn += fn

    del train_array, test_array
    del train, test
    del train_features, test_features
    del train_scaled, test_scaled
    del train_scores, test_scores
    del predictions, actual, model

result = pd.DataFrame(results)

assert len(result) == 81, (
    f"Expected 81 labelled channels, found {len(result)}"
)

micro_precision = (
    total_tp / (total_tp + total_fp)
    if total_tp + total_fp else 0.0
)

micro_recall = (
    total_tp / (total_tp + total_fn)
    if total_tp + total_fn else 0.0
)

micro_f1 = (
    2 * micro_precision * micro_recall
    / (micro_precision + micro_recall)
    if micro_precision + micro_recall else 0.0
)

macro_precision = float(result["precision"].mean())
macro_recall = float(result["recall"].mean())
macro_f1 = float(result["f1"].mean())

output_path = OUTPUT_DIR / "baseline_isolation_forest_metrics.csv"
result.to_csv(output_path, index=False)

print("\n========== ISOLATION FOREST RESULTS ==========")
print("Evaluated labelled channels:", len(result))
print("True positives:", total_tp)
print("False positives:", total_fp)
print("False negatives:", total_fn)

print(f"Micro precision: {micro_precision:.6f}")
print(f"Micro recall:    {micro_recall:.6f}")
print(f"Micro F1:        {micro_f1:.6f}")

print(f"Macro precision: {macro_precision:.6f}")
print(f"Macro recall:    {macro_recall:.6f}")
print(f"Macro F1:        {macro_f1:.6f}")

print("\n========== CHANNEL PERFORMANCE ==========")
print("Zero-F1 channels:", int((result["f1"] == 0).sum()))
print("Median channel F1:", f"{result['f1'].median():.6f}")

print("\n========== TOP 10 CHANNELS ==========")
print(
    result.sort_values("f1", ascending=False)[
        ["channel", "precision", "recall", "f1"]
    ].head(10).to_string(index=False)
)

print("\n========== LOWEST 10 CHANNELS ==========")
print(
    result.sort_values("f1")[
        ["channel", "precision", "recall", "f1"]
    ].head(10).to_string(index=False)
)

print("\nISOLATION FOREST EXPERIMENT PASSED.")
print("Saved:", output_path)