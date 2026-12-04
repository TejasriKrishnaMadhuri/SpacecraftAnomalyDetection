from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[2]

TRAIN_DIR = ROOT / "data/raw/train"
TEST_DIR = ROOT / "data/raw/test"
LABEL_DIR = ROOT / "data/processed/labels"
OUTPUT_DIR = ROOT / "data/interim"

WINDOW_SIZE = 31
TRAIN_QUANTILE = 0.995

results = []

total_tp = 0
total_fp = 0
total_fn = 0

print("========== LOCAL MEDIAN RESIDUAL DETECTOR ==========")
print("Window size:", WINDOW_SIZE)
print("Threshold quantile:", TRAIN_QUANTILE)
print("Threshold calibration: training residuals only")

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

    # Estimate local baselines independently for train and test.
    train_local_median = median_filter(
        train, size=WINDOW_SIZE, mode="nearest"
    )
    test_local_median = median_filter(
        test, size=WINDOW_SIZE, mode="nearest"
    )

    # Residual = absolute difference from local median.
    train_residual = np.abs(train - train_local_median)
    test_residual = np.abs(test - test_local_median)

    # Calibrate the threshold exclusively on training residuals.
    threshold = float(
        np.quantile(train_residual, TRAIN_QUANTILE)
    )

    predictions = test_residual > threshold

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
        "window_size": WINDOW_SIZE,
        "threshold_quantile": TRAIN_QUANTILE,
        "threshold": threshold,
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
    del train_local_median, test_local_median
    del train_residual, test_residual
    del predictions, actual

result = pd.DataFrame(results)

assert len(result) == 81, (
    f"Expected 81 evaluated channels, found {len(result)}"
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

output_path = OUTPUT_DIR / "baseline_local_median_metrics.csv"
result.to_csv(output_path, index=False)

print("\n========== LOCAL MEDIAN RESULTS ==========")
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

print("\nLOCAL MEDIAN EXPERIMENT PASSED.")
print("Saved:", output_path)