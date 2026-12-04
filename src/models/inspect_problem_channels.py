from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

TRAIN_DIR = ROOT / "data/raw/train"
TEST_DIR = ROOT / "data/raw/test"
LABEL_DIR = ROOT / "data/processed/labels"
BASELINE = ROOT / "data/interim/baseline_robust_zscore_metrics.csv"
OUTPUT = ROOT / "data/interim/problem_channel_investigation.csv"

baseline = pd.read_csv(BASELINE)

selected = [
    "A-1", "D-5", "R-1", "P-14", "D-12",
    "A-8", "A-9", "E-3", "F-2", "E-4",
    "D-15", "D-16", "E-1", "M-3", "M-4",
]

rows = []

print("========== PROBLEM CHANNEL INVESTIGATION ==========")

for channel in selected:
    train_path = TRAIN_DIR / f"{channel}.npy"
    test_path = TEST_DIR / f"{channel}.npy"
    label_path = LABEL_DIR / f"{channel}.npz"

    train_array = np.load(train_path, mmap_mode="r", allow_pickle=False)
    test_array = np.load(test_path, mmap_mode="r", allow_pickle=False)

    train = np.asarray(train_array[:, 0], dtype=np.float64)
    test = np.asarray(test_array[:, 0], dtype=np.float64)

    center = float(np.median(train))
    mad = float(np.median(np.abs(train - center)))
    iqr = float(np.percentile(train, 75) - np.percentile(train, 25))
    std = float(np.std(train))

    if mad > 0:
        scale = 1.4826 * mad
        method = "MAD"
    elif iqr > 0:
        scale = iqr / 1.349
        method = "IQR"
    elif std > 0:
        scale = std
        method = "STD"
    else:
        scale = 0.0
        method = "constant"

    if scale > 0:
        train_scores = np.abs(train - center) / scale
        test_scores = np.abs(test - center) / scale
    else:
        train_scores = np.abs(train - center)
        test_scores = np.abs(test - center)

    threshold = float(np.quantile(train_scores, 0.995))

    with np.load(label_path, allow_pickle=False) as labels:
        actual = labels["is_anomaly"].astype(bool)

    predictions = test_scores > threshold

    anomaly_scores = test_scores[actual]
    normal_scores = test_scores[~actual]

    baseline_row = baseline.loc[
        baseline["channel"] == channel
    ].iloc[0]

    row = {
        "channel": channel,
        "scale_method": method,
        "train_min": float(np.min(train)),
        "train_max": float(np.max(train)),
        "train_median": center,
        "train_std": std,
        "train_mad": mad,
        "train_iqr": iqr,
        "scale": scale,
        "threshold": threshold,
        "test_min": float(np.min(test)),
        "test_max": float(np.max(test)),
        "test_median": float(np.median(test)),
        "test_q99": float(np.percentile(test, 99)),
        "anomaly_score_median": (
            float(np.median(anomaly_scores))
            if len(anomaly_scores) else np.nan
        ),
        "normal_score_median": (
            float(np.median(normal_scores))
            if len(normal_scores) else np.nan
        ),
        "anomaly_score_q95": (
            float(np.percentile(anomaly_scores, 95))
            if len(anomaly_scores) else np.nan
        ),
        "normal_score_q99": (
            float(np.percentile(normal_scores, 99))
            if len(normal_scores) else np.nan
        ),
        "predicted_steps": int(predictions.sum()),
        "actual_anomaly_steps": int(actual.sum()),
        "baseline_f1": float(baseline_row["f1"]),
    }

    rows.append(row)

    print(
        f"{channel:5s} | method={method:8s} | "
        f"scale={scale:.8g} | threshold={threshold:.4f} | "
        f"test_range=[{np.min(test):.5f}, {np.max(test):.5f}]"
    )

    del train_array, test_array, train, test
    del train_scores, test_scores, actual, predictions

result = pd.DataFrame(rows)
result.to_csv(OUTPUT, index=False)

assert len(result) == len(selected)

print("\n========== INVESTIGATION SUMMARY ==========")
print("Channels inspected:", len(result))
print("Near-zero training scales:", int((result["scale"] < 1e-10).sum()))
print("Largest threshold:", float(result["threshold"].max()))
print("Smallest threshold:", float(result["threshold"].min()))

print("\n========== ANOMALY VS NORMAL SCORE COMPARISON ==========")
print(
    result[
        ["channel", "anomaly_score_median",
         "normal_score_median", "threshold", "baseline_f1"]
    ].to_string(index=False)
)

print("\nPROBLEM CHANNEL INVESTIGATION PASSED.")
print("Saved:", OUTPUT)