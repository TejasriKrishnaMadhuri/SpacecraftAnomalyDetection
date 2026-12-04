from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT / "data/raw/train"
TEST_DIR = ROOT / "data/raw/test"
OUTPUT_DIR = ROOT / "data/interim"

records = []

for train_path in sorted(TRAIN_DIR.glob("*.npy")):
    channel = train_path.stem

    train = np.load(train_path, mmap_mode="r", allow_pickle=False)
    test = np.load(
        TEST_DIR / f"{channel}.npy",
        mmap_mode="r",
        allow_pickle=False
    )

    train_values = train[:, 0]
    test_values = test[:, 0]

    train_min = float(np.min(train_values))
    train_max = float(np.max(train_values))
    train_range = train_max - train_min
    train_std = float(np.std(train_values))

    if train_range == 0:
        category = "exactly_constant"
    elif train_range <= 1e-12:
        category = "numerically_constant"
    elif train_range <= 1e-3:
        category = "very_low_variation"
    else:
        category = "variable"

    records.append({
        "channel": channel,
        "category": category,
        "train_min": train_min,
        "train_max": train_max,
        "train_range": train_range,
        "train_std": train_std,
        "test_min": float(np.min(test_values)),
        "test_max": float(np.max(test_values)),
        "test_std": float(np.std(test_values)),
        "train_unique_values": int(np.unique(train_values).size),
    })

    del train, test, train_values, test_values

result = pd.DataFrame(records)

output_path = OUTPUT_DIR / "low_variance_channel_analysis.csv"
result.to_csv(output_path, index=False)

print("========== LOW-VARIANCE CHANNEL ANALYSIS ==========")
print("\nCategory counts:")
print(result["category"].value_counts().to_string())

print("\nChannels with exactly or numerically constant training telemetry:")
print(
    result[result["category"].isin([
        "exactly_constant",
        "numerically_constant"
    ])].to_string(index=False)
)

print("\nChannels with very low training variation:")
print(
    result[result["category"] == "very_low_variation"]
    .to_string(index=False)
)

assert len(result) == 82
assert result["category"].notna().all()

print("\nLOW-VARIANCE ANALYSIS PASSED.")
print("Saved:", output_path)