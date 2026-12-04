from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

TRAIN_DIR = ROOT / "data/raw/train"
TEST_DIR = ROOT / "data/raw/test"
OUTPUT_DIR = ROOT / "data/interim"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

audit_rows = []
channel_sets = {}

print("Starting memory-mapped telemetry audit...")
print("Raw arrays will not be modified.\n")

for split, directory in [("train", TRAIN_DIR), ("test", TEST_DIR)]:
    files = sorted(directory.glob("*.npy"))
    channel_sets[split] = {path.stem for path in files}

    if len(files) != 82:
        raise ValueError(
            f"Expected 82 {split} files, found {len(files)}"
        )

    for index, path in enumerate(files, start=1):
        array = np.load(
            path,
            mmap_mode="r",
            allow_pickle=False,
        )

        if array.ndim != 2:
            raise ValueError(f"Expected 2D array: {path.name}")

        rows, columns = array.shape

        if rows == 0 or columns < 2:
            raise ValueError(f"Invalid array shape: {path.name}")

        finite_count = 0
        nonfinite_count = 0
        telemetry_sum = 0.0
        telemetry_sumsq = 0.0
        telemetry_min = float("inf")
        telemetry_max = float("-inf")
        outside_range_count = 0

        # Process in small row batches to limit memory usage.
        batch_size = 512

        for start in range(0, rows, batch_size):
            end = min(start + batch_size, rows)
            batch = array[start:end]

            finite = np.isfinite(batch)
            finite_count += int(finite.sum())
            nonfinite_count += int(finite.size - finite.sum())

            telemetry = batch[:, 0]
            telemetry_finite = telemetry[np.isfinite(telemetry)]

            if telemetry_finite.size:
                telemetry_sum += float(telemetry_finite.sum())
                telemetry_sumsq += float(
                    np.square(telemetry_finite).sum()
                )
                telemetry_min = min(
                    telemetry_min,
                    float(telemetry_finite.min()),
                )
                telemetry_max = max(
                    telemetry_max,
                    float(telemetry_finite.max()),
                )
                outside_range_count += int(
                    ((telemetry_finite < -1) |
                     (telemetry_finite > 1)).sum()
                )

        telemetry_count = rows - int(
            np.isnan(np.asarray(array[:, 0])).sum()
        ) if np.issubdtype(array.dtype, np.floating) else rows

        if telemetry_count == 0:
            raise ValueError(f"No valid telemetry values: {path.name}")

        telemetry_mean = telemetry_sum / telemetry_count
        telemetry_variance = max(
            telemetry_sumsq / telemetry_count -
            telemetry_mean ** 2,
            0.0,
        )
        telemetry_std = telemetry_variance ** 0.5

        # Inspect command-feature columns without loading the full array.
        binary_command_columns = 0
        nonbinary_command_columns = 0
        command_columns_checked = 0

        for column in range(1, columns):
            unique_values = set()

            for start in range(0, rows, batch_size):
                end = min(start + batch_size, rows)
                values = np.unique(array[start:end, column])
                unique_values.update(values.tolist())

            command_columns_checked += 1

            if unique_values.issubset({0, 1, 0.0, 1.0}):
                binary_command_columns += 1
            else:
                nonbinary_command_columns += 1

        audit_rows.append({
            "channel": path.stem,
            "split": split,
            "rows": rows,
            "columns": columns,
            "dtype": str(array.dtype),
            "total_values": int(array.size),
            "finite_values": finite_count,
            "nonfinite_values": nonfinite_count,
            "telemetry_min": telemetry_min,
            "telemetry_max": telemetry_max,
            "telemetry_mean": telemetry_mean,
            "telemetry_std": telemetry_std,
            "telemetry_constant": telemetry_min == telemetry_max,
            "telemetry_outside_minus1_plus1": outside_range_count,
            "command_columns_checked": command_columns_checked,
            "binary_command_columns": binary_command_columns,
            "nonbinary_command_columns": nonbinary_command_columns,
        })

        print(
            f"[{split.upper()} {index:02d}/82] "
            f"{path.name}: shape={array.shape}, "
            f"dtype={array.dtype}, "
            f"nonfinite={nonfinite_count}"
        )

        del array

if channel_sets["train"] != channel_sets["test"]:
    raise ValueError("Train/test channel IDs do not match.")

audit = pd.DataFrame(audit_rows)

output_path = OUTPUT_DIR / "telemetry_audit.csv"
audit.to_csv(output_path, index=False)

print("\n========== TELEMETRY AUDIT SUMMARY ==========")
print("Total arrays inspected:", len(audit))
print("Train arrays:", (audit["split"] == "train").sum())
print("Test arrays:", (audit["split"] == "test").sum())
print("Unique channels:", audit["channel"].nunique())
print("Train/test channel IDs match:", True)
print("Total telemetry values:", int(audit["total_values"].sum()))
print("Non-finite values:", int(audit["nonfinite_values"].sum()))

print("\nArray shape distribution:")
print(
    audit.groupby(["split", "columns"])
    .size()
    .to_string()
)

print("\nConstant telemetry columns:")
print(
    audit.groupby("split")["telemetry_constant"]
    .sum()
    .to_string()
)

print("\nTelemetry values outside [-1, 1]:")
print(
    audit.groupby("split")["telemetry_outside_minus1_plus1"]
    .sum()
    .to_string()
)

print("\nCommand-feature columns:")
print("Binary:", int(audit["binary_command_columns"].sum()))
print("Non-binary:", int(audit["nonbinary_command_columns"].sum()))

print("\nAudit CSV:", output_path)

assert len(audit) == 164
assert audit["channel"].nunique() == 82
assert audit["nonfinite_values"].sum() == 0
assert audit["nonbinary_command_columns"].sum() == 0

print("\nFULL TELEMETRY AUDIT PASSED.")