from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT / "data/raw/train"
TEST_DIR = ROOT / "data/raw/test"
LABEL_DIR = ROOT / "data/processed/labels"
OUTPUT_DIR = ROOT / "data/interim"

TOLERANCES = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05]

channels = []

for train_path in sorted(TRAIN_DIR.glob("*.npy")):
    channel = train_path.stem
    label_path = LABEL_DIR / f"{channel}.npz"

    if not label_path.exists():
        continue

    train = np.load(train_path, mmap_mode="r", allow_pickle=False)[:, 0]

    if np.unique(train).size != 1:
        continue

    test = np.load(
        TEST_DIR / f"{channel}.npy",
        mmap_mode="r",
        allow_pickle=False
    )[:, 0]

    with np.load(label_path, allow_pickle=False) as labels:
        actual = labels["is_anomaly"].astype(bool)

    if len(test) != len(actual):
        raise ValueError(f"Length mismatch for {channel}")

    channels.append((channel, float(train[0]), test, actual))

if len(channels) != 16:
    raise RuntimeError(
        f"Expected 16 constant-training channels; found {len(channels)}"
    )

summary_rows = []
detail_rows = []

for tolerance in TOLERANCES:
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    for channel, center, test, actual in channels:
        predictions = np.abs(test - center) > tolerance

        tp = int(np.count_nonzero(predictions & actual))
        fp = int(np.count_nonzero(predictions & ~actual))
        fn = int(np.count_nonzero(~predictions & actual))
        tn = int(np.count_nonzero(~predictions & ~actual))

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn

        detail_rows.append({
            "tolerance": tolerance,
            "channel": channel,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
        })

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0.0
    )
    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    summary_rows.append({
        "tolerance": tolerance,
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "TN": total_tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    })

summary = pd.DataFrame(summary_rows)
details = pd.DataFrame(detail_rows)

summary.to_csv(
    OUTPUT_DIR / "constant_channel_tolerance_sensitivity.csv",
    index=False
)
details.to_csv(
    OUTPUT_DIR / "constant_channel_tolerance_by_channel.csv",
    index=False
)

print("========== CONSTANT CHANNEL TOLERANCE SENSITIVITY ==========")
print("Channels evaluated:", len(channels))
print("Tolerances tested:", TOLERANCES)
print(summary.to_string(index=False))

print("\n========== A-1 AND R-1 ==========")
print(
    details[details["channel"].isin(["A-1", "R-1"])]
    .to_string(index=False)
)

print("\nSaved aggregate and per-channel reports.")
print("TOLERANCE SENSITIVITY EXPERIMENT PASSED.")