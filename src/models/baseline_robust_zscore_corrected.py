from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

TRAIN_DIR = ROOT / "data/raw/train"
TEST_DIR = ROOT / "data/raw/test"
LABEL_DIR = ROOT / "data/processed/labels"
OUTPUT_DIR = ROOT / "data/interim"

QUANTILE = 0.995

results = []

total_tp = 0
total_fp = 0
total_fn = 0

print("========== CORRECTED ROBUST Z-SCORE ==========")
print("Threshold calibration: training data only")
print("Training score quantile:", QUANTILE)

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

    center = float(np.median(train))

    mad = float(np.median(np.abs(train - center)))
    iqr = float(
        np.percentile(train, 75) - np.percentile(train, 25)
    )
    std = float(np.std(train))

    # Exact uniqueness check avoids treating floating-point
    # round-off as genuine training variation.
    if np.unique(train).size == 1:
        scale = 0.0
        scale_method = "CONSTANT"
    elif mad > 0:
        scale = 1.4826 * mad
        scale_method = "MAD"
    elif iqr > 0:
        scale = iqr / 1.349
        scale_method = "IQR"
    elif std > 0:
        scale = std
        scale_method = "STD"
    else:
        scale = 0.0
        scale_method = "CONSTANT"

    if scale_method == "CONSTANT":
        train_scores = np.abs(train - center)
        test_scores = np.abs(test - center)
    else:
        train_scores = np.abs(train - center) / scale
        test_scores = np.abs(test - center) / scale

    threshold = float(np.quantile(train_scores, QUANTILE))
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
        "scale_method": scale_method,
        "train_center": center,
        "train_scale": scale,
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
    del train, test, train_scores, test_scores
    del predictions, actual

result = pd.DataFrame(results)

assert len(result) == 81, (
    f"Expected 81 labelled channels, found {len(result)}"
)

assert (
    result.loc[
        result["channel"].isin(["A-1", "R-1"]),
        "scale_method"
    ] == "CONSTANT"
).all(), "A-1 or R-1 was not classified as constant."

total_precision = (
    total_tp / (total_tp + total_fp)
    if total_tp + total_fp else 0.0
)

total_recall = (
    total_tp / (total_tp + total_fn)
    if total_tp + total_fn else 0.0
)

total_f1 = (
    2 * total_precision * total_recall
    / (total_precision + total_recall)
    if total_precision + total_recall else 0.0
)

output_path = OUTPUT_DIR / "baseline_robust_zscore_corrected_metrics.csv"
result.to_csv(output_path, index=False)

print("\n========== CORRECTED RESULTS ==========")
print("Evaluated channels:", len(result))
print("True positives:", total_tp)
print("False positives:", total_fp)
print("False negatives:", total_fn)
print(f"Micro precision: {total_precision:.6f}")
print(f"Micro recall:    {total_recall:.6f}")
print(f"Micro F1:        {total_f1:.6f}")

print("\n========== SCALE METHOD COUNTS ==========")
print(result["scale_method"].value_counts().to_string())

print("\n========== A-1 AND R-1 ==========")
print(
    result[result["channel"].isin(["A-1", "R-1"])][
        [
            "channel", "scale_method", "threshold",
            "true_positive", "false_positive",
            "false_negative", "precision", "recall", "f1"
        ]
    ].to_string(index=False)
)

print("\nCORRECTED ROBUST Z-SCORE EXPERIMENT PASSED.")
print("Saved:", output_path)