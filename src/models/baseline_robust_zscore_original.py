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

print("========== ROBUST Z-SCORE BASELINE ==========")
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

    # Estimate location and scale using training telemetry only.
    center = float(np.median(train))

    mad = float(np.median(np.abs(train - center)))
    iqr = float(np.percentile(train, 75) - np.percentile(train, 25))
    std = float(np.std(train))

    if mad > 0:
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
        scale_method = "constant"

    if scale > 0:
        train_scores = np.abs(train - center) / scale
        test_scores = np.abs(test - center) / scale
    else:
        # Constant training channels use absolute deviation.
        train_scores = np.abs(train - center)
        test_scores = np.abs(test - center)

    threshold = float(np.quantile(train_scores, QUANTILE))

    # Strict comparison avoids flagging zero-score observations
    # when the training distribution is perfectly constant.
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

    del train_array, test_array, train, test
    del train_scores, test_scores, predictions, actual

result = pd.DataFrame(results)

assert len(result) == 81, (
    f"Expected 81 evaluated channels, found {len(result)}"
)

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

output_path = OUTPUT_DIR / "baseline_robust_zscore_metrics.csv"
result.to_csv(output_path, index=False)

print("\n========== EVALUATION RESULTS ==========")
print("Evaluated labelled channels:", len(result))
print("True positives:", total_tp)
print("False positives:", total_fp)
print("False negatives:", total_fn)
print(f"Micro precision: {total_precision:.6f}")
print(f"Micro recall:    {total_recall:.6f}")
print(f"Micro F1:        {total_f1:.6f}")

print("\n========== CHANNEL SCALE METHODS ==========")
print(result["scale_method"].value_counts().to_string())

print("\n========== TOP CHANNEL F1 SCORES ==========")
print(
    result.sort_values("f1", ascending=False)[
        ["channel", "precision", "recall", "f1"]
    ].head(10).to_string(index=False)
)

print("\n========== LOWEST CHANNEL F1 SCORES ==========")
print(
    result.sort_values("f1")[
        ["channel", "precision", "recall", "f1"]
    ].head(10).to_string(index=False)
)

print("\nBASELINE ROBUST Z-SCORE EXPERIMENT PASSED.")
print("Saved:", output_path)