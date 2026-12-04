from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler

ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT / "data/raw/train"
TEST_DIR = ROOT / "data/raw/test"
INPUT = ROOT / "data/interim/scaling_method_comparison.csv"
OUTPUT = ROOT / "data/interim/scaling_low_variation_raw_audit.csv"

comparison = pd.read_csv(INPUT)
channels = comparison.loc[
    comparison["category"] == "very_low_variation", "channel"
].tolist()

rows = []

for channel in channels:
    train_array = np.load(
        TRAIN_DIR / f"{channel}.npy",
        mmap_mode="r",
        allow_pickle=False,
    )
    test_array = np.load(
        TEST_DIR / f"{channel}.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    train = np.asarray(train_array[:, 0], dtype=np.float64).reshape(-1, 1)
    test = np.asarray(test_array[:, 0], dtype=np.float64).reshape(-1, 1)

    standard = StandardScaler().fit(train)
    robust = RobustScaler().fit(train)

    row = {
        "channel": channel,
        "train_min": float(np.min(train)),
        "train_max": float(np.max(train)),
        "train_unique_values": int(np.unique(train).size),
        "train_median": float(np.median(train)),
        "train_std": float(np.std(train)),
        "train_iqr": float(
            np.percentile(train, 75) - np.percentile(train, 25)
        ),
        "test_min": float(np.min(test)),
        "test_max": float(np.max(test)),
        "test_median": float(np.median(test)),
        "test_q01": float(np.percentile(test, 1)),
        "test_q99": float(np.percentile(test, 99)),
        "standard_center": float(standard.mean_[0]),
        "standard_scale": float(standard.scale_[0]),
        "robust_center": float(robust.center_[0]),
        "robust_scale": float(robust.scale_[0]),
    }

    rows.append(row)

result = pd.DataFrame(rows)
result.to_csv(OUTPUT, index=False)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", None)

print("========== RAW DISTRIBUTION AND SCALER AUDIT ==========")
print(result.to_string(index=False))

print("\nE-6 SPECIFIC CHECK")
e6 = result[result["channel"] == "E-6"]

if not e6.empty:
    print(e6.to_string(index=False))
    print(
        "\nRobustScaler fallback scale used:",
        bool(e6.iloc[0]["train_iqr"] == 0 and e6.iloc[0]["robust_scale"] == 1),
    )

assert len(result) == 8
assert result["channel"].is_unique

print("\nRAW DISTRIBUTION AUDIT PASSED.")
print("Saved:", OUTPUT)