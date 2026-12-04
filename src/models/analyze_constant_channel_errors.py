from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

TRAIN_DIR = ROOT / "data/raw/train"
TEST_DIR = ROOT / "data/raw/test"
LABEL_DIR = ROOT / "data/processed/labels"
OUTPUT_DIR = ROOT / "data/interim"

rows = []

for train_path in sorted(TRAIN_DIR.glob("*.npy")):
    channel = train_path.stem
    label_path = LABEL_DIR / f"{channel}.npz"

    if not label_path.exists():
        continue

    train = np.load(
        train_path, mmap_mode="r", allow_pickle=False
    )[:, 0]

    if np.unique(train).size != 1:
        continue

    test = np.load(
        TEST_DIR / f"{channel}.npy",
        mmap_mode="r",
        allow_pickle=False
    )[:, 0]

    constant_value = float(train[0])
    predictions = np.asarray(test != constant_value)

    with np.load(label_path, allow_pickle=False) as labels:
        actual = labels["is_anomaly"].astype(bool)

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

    rows.append({
        "channel": channel,
        "training_constant": constant_value,
        "test_length": len(test),
        "test_unique_values": len(np.unique(test)),
        "predicted_anomalies": int(predictions.sum()),
        "actual_anomalies": int(actual.sum()),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    })

result = pd.DataFrame(rows)

assert len(result) == 16, (
    f"Expected 16 constant-training channels, found {len(result)}"
)

output = OUTPUT_DIR / "constant_channel_error_analysis.csv"
result.to_csv(output, index=False)

print("========== CONSTANT CHANNEL ERROR ANALYSIS ==========")
print("Channels evaluated:", len(result))
print("Total true positives:", int(result["true_positive"].sum()))
print("Total false positives:", int(result["false_positive"].sum()))
print("Total false negatives:", int(result["false_negative"].sum()))

print("\n========== CHANNEL RESULTS ==========")
print(
    result[
        [
            "channel", "training_constant",
            "predicted_anomalies", "actual_anomalies",
            "precision", "recall", "f1"
        ]
    ].to_string(index=False)
)

print("\nSaved:", output)
print("\nCONSTANT CHANNEL ANALYSIS PASSED.")