from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT / "data/raw/train"
TEST_DIR = ROOT / "data/raw/test"
LABEL_DIR = ROOT / "data/processed/labels"
OUTPUT_DIR = ROOT / "data/interim"

def calculate_statistics(values):
    values = np.asarray(values)

    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "q01": float(np.percentile(values, 1)),
        "q25": float(np.percentile(values, 25)),
        "q75": float(np.percentile(values, 75)),
        "q99": float(np.percentile(values, 99)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "iqr": float(
            np.percentile(values, 75)
            - np.percentile(values, 25)
        ),
        "outside_minus1_plus1": int(
            np.count_nonzero((values < -1) | (values > 1))
        ),
        "constant": bool(np.all(values == values[0])),
    }


results = []

train_files = sorted(TRAIN_DIR.glob("*.npy"))
test_files = sorted(TEST_DIR.glob("*.npy"))

if len(train_files) != 82 or len(test_files) != 82:
    raise ValueError("Expected exactly 82 train and 82 test files.")

for train_path in train_files:
    channel = train_path.stem
    test_path = TEST_DIR / f"{channel}.npy"

    if not test_path.exists():
        raise FileNotFoundError(f"Missing test file: {channel}")

    train_array = np.load(
        train_path, mmap_mode="r", allow_pickle=False
    )
    test_array = np.load(
        test_path, mmap_mode="r", allow_pickle=False
    )

    if train_array.ndim != 2 or test_array.ndim != 2:
        raise ValueError(f"Invalid array dimensions: {channel}")

    if train_array.shape[1] != test_array.shape[1]:
        raise ValueError(f"Feature width mismatch: {channel}")

    train_values = train_array[:, 0]
    test_values = test_array[:, 0]

    train_stats = calculate_statistics(train_values)
    test_stats = calculate_statistics(test_values)

    train_std = train_stats["std"]
    train_iqr = train_stats["iqr"]

    results.append({
        "channel": channel,
        "label_status": (
            "labelled"
            if (LABEL_DIR / f"{channel}.npz").exists()
            else "unlabelled"
        ),
        "feature_width": train_array.shape[1],
        "train_steps": len(train_values),
        "test_steps": len(test_values),

        **{
            f"train_{key}": value
            for key, value in train_stats.items()
        },
        **{
            f"test_{key}": value
            for key, value in test_stats.items()
        },

        "mean_difference": (
            test_stats["mean"] - train_stats["mean"]
        ),
        "mean_shift_in_train_std": (
            (test_stats["mean"] - train_stats["mean"]) / train_std
            if train_std > 0 else np.nan
        ),
        "std_ratio_test_to_train": (
            test_stats["std"] / train_std
            if train_std > 0 else np.nan
        ),
        "median_difference": (
            test_stats["median"] - train_stats["median"]
        ),
        "iqr_ratio_test_to_train": (
            test_stats["iqr"] / train_iqr
            if train_iqr > 0 else np.nan
        ),
    })

    del train_array, test_array, train_values, test_values

result = pd.DataFrame(results)

output_path = OUTPUT_DIR / "train_test_distribution_comparison.csv"
result.to_csv(output_path, index=False)

print("========== TRAIN / TEST DISTRIBUTION COMPARISON ==========")
print("Channels compared:", len(result))
print("Labelled channels:", (result["label_status"] == "labelled").sum())
print("Unlabelled channels:", (result["label_status"] == "unlabelled").sum())

print("\nConstant training telemetry channels:",
      int(result["train_constant"].sum()))

print("Constant test telemetry channels:",
      int(result["test_constant"].sum()))

print("\nChannels with largest absolute mean shift (train std units):")
print(
    result.dropna(subset=["mean_shift_in_train_std"])
    .assign(
        absolute_mean_shift=lambda df:
            df["mean_shift_in_train_std"].abs()
    )
    .sort_values("absolute_mean_shift", ascending=False)
    [["channel", "train_mean", "test_mean",
      "mean_shift_in_train_std"]]
    .head(12).to_string(index=False)
)

print("\nChannels with largest test/train standard deviation ratios:")
print(
    result.dropna(subset=["std_ratio_test_to_train"])
    .sort_values("std_ratio_test_to_train", ascending=False)
    [["channel", "train_std", "test_std",
      "std_ratio_test_to_train"]]
    .head(12).to_string(index=False)
)

print("\nM-6 distribution:")
print(
    result[result["channel"] == "M-6"]
    [["train_mean", "test_mean", "train_std", "test_std",
      "train_minimum", "train_maximum",
      "test_minimum", "test_maximum",
      "mean_shift_in_train_std", "std_ratio_test_to_train"]]
    .to_string(index=False)
)

assert len(result) == 82
assert (result["label_status"] == "labelled").sum() == 81
assert (result["label_status"] == "unlabelled").sum() == 1
assert result["train_constant"].sum() == 16
assert result["test_constant"].sum() == 0

print("\nTRAIN / TEST DISTRIBUTION COMPARISON PASSED.")
print("Saved:", output_path)