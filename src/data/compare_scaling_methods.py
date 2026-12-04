from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler

ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT / "data/raw/train"
TEST_DIR = ROOT / "data/raw/test"
OUTPUT_DIR = ROOT / "data/interim"

results = []

for train_path in sorted(TRAIN_DIR.glob("*.npy")):
    channel = train_path.stem
    test_path = TEST_DIR / f"{channel}.npy"

    train_array = np.load(train_path, mmap_mode="r", allow_pickle=False)
    test_array = np.load(test_path, mmap_mode="r", allow_pickle=False)

    train = np.asarray(train_array[:, 0], dtype=np.float64).reshape(-1, 1)
    test = np.asarray(test_array[:, 0], dtype=np.float64).reshape(-1, 1)

    train_std = float(np.std(train))
    train_iqr = float(np.percentile(train, 75) - np.percentile(train, 25))

    category = (
        "constant" if np.all(train == train[0])
        else "very_low_variation" if train_std < 0.01
        else "variable"
    )

    row = {
        "channel": channel,
        "category": category,
        "train_std": train_std,
        "train_iqr": train_iqr,
    }

    for name, scaler in [
        ("standard", StandardScaler()),
        ("robust", RobustScaler()),
    ]:
        scaler.fit(train)

        transformed_train = scaler.transform(train)
        transformed_test = scaler.transform(test)

        row[f"{name}_train_mean"] = float(np.mean(transformed_train))
        row[f"{name}_train_std"] = float(np.std(transformed_train))
        row[f"{name}_test_mean"] = float(np.mean(transformed_test))
        row[f"{name}_test_std"] = float(np.std(transformed_test))
        row[f"{name}_test_min"] = float(np.min(transformed_test))
        row[f"{name}_test_max"] = float(np.max(transformed_test))
        row[f"{name}_test_abs_max"] = float(np.max(np.abs(transformed_test)))

        row[f"{name}_extreme_test_count"] = int(
            np.count_nonzero(np.abs(transformed_test) > 10)
        )

        del transformed_train, transformed_test

    results.append(row)

    del train_array, test_array, train, test

result = pd.DataFrame(results)

output_path = OUTPUT_DIR / "scaling_method_comparison.csv"
result.to_csv(output_path, index=False)

print("========== SCALING METHOD COMPARISON ==========")
print("Channels evaluated:", len(result))

print("\nTraining channel categories:")
print(result["category"].value_counts().to_string())

for name in ["standard", "robust"]:
    print(f"\n{name.upper()} SCALER")
    print(
        "Channels with test values exceeding absolute 10:",
        int(result[f"{name}_extreme_test_count"].gt(0).sum())
    )
    print(
        "Largest absolute transformed test value:",
        float(result[f"{name}_test_abs_max"].max())
    )

print("\nLargest transformed test values:")
print(
    result.sort_values(
        "standard_test_abs_max", ascending=False
    )[
        ["channel", "category",
         "standard_test_abs_max", "robust_test_abs_max"]
    ].head(12).to_string(index=False)
)

print("\nM-6 scaling comparison:")
print(
    result[result["channel"] == "M-6"][
        ["channel", "category", "train_std",
         "standard_test_min", "standard_test_max",
         "robust_test_min", "robust_test_max"]
    ].to_string(index=False)
)

assert len(result) == 82
assert result["category"].value_counts()["constant"] == 16
assert result["category"].value_counts()["constant"] == 16
assert (
    result["category"].value_counts()["variable"]
    + result["category"].value_counts()["very_low_variation"]
) == 66

print("\nSCALING COMPARISON PASSED.")
print("Saved:", output_path)