from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT / "data/raw/train"
TEST_DIR = ROOT / "data/raw/test"
OUTPUT_DIR = ROOT / "data/interim"

rows = []

for split, directory in [("train", TRAIN_DIR), ("test", TEST_DIR)]:
    files = sorted(directory.glob("*.npy"))

    for index, path in enumerate(files, start=1):
        array = np.load(path, mmap_mode="r", allow_pickle=False)

        count = 0
        total = 0.0
        total_squares = 0.0
        minimum = float("inf")
        maximum = float("-inf")
        outside = 0
        unique_values = set()
        chunks = []

        batch_size = 512

        for start in range(0, array.shape[0], batch_size):
            batch = np.asarray(array[start:start + batch_size, 0])
            batch = batch[np.isfinite(batch)]

            if batch.size == 0:
                continue

            count += batch.size
            total += float(batch.sum())
            total_squares += float(np.square(batch).sum())
            minimum = min(minimum, float(batch.min()))
            maximum = max(maximum, float(batch.max()))

            outside += int(((batch < -1) | (batch > 1)).sum())

            unique_values.update(np.unique(batch).tolist())

            chunks.append(batch)

        if count == 0:
            raise ValueError(f"No finite telemetry: {path.name}")

        values = np.concatenate(chunks)

        mean = total / count
        variance = max(total_squares / count - mean ** 2, 0.0)

        rows.append({
            "channel": path.stem,
            "split": split,
            "samples": count,
            "minimum": minimum,
            "maximum": maximum,
            "mean": mean,
            "std": variance ** 0.5,
            "median": float(np.median(values)),
            "q25": float(np.percentile(values, 25)),
            "q75": float(np.percentile(values, 75)),
            "unique_values": len(unique_values),
            "outside_minus1_plus1": outside,
            "outside_percentage": outside / count * 100,
        })

        print(
            f"[{split.upper()} {index:02d}/82] "
            f"{path.stem}: min={minimum:.5f}, "
            f"max={maximum:.5f}, std={variance ** 0.5:.5f}"
        )

        del array, values, chunks

distribution = pd.DataFrame(rows)

output_path = OUTPUT_DIR / "telemetry_distribution.csv"
distribution.to_csv(output_path, index=False)

print("\n========== DISTRIBUTION SUMMARY ==========")
print("Channels analysed:", distribution["channel"].nunique())
print("Distribution records:", len(distribution))

for split in ["train", "test"]:
    subset = distribution[distribution["split"] == split]

    print(f"\n{split.upper()}:")
    print("Median of channel means:", subset["mean"].median())
    print("Median of channel standard deviations:", subset["std"].median())
    print("Channels with constant telemetry:",
          int((subset["std"] == 0).sum()))
    print("Total values outside [-1, 1]:",
          int(subset["outside_minus1_plus1"].sum()))

print("\nExtreme telemetry channels:")

print(
    distribution.sort_values(
        "maximum", ascending=False
    )[["channel", "split", "minimum", "maximum", "std"]]
    .head(10).to_string(index=False)
)

assert len(distribution) == 164
assert distribution["channel"].nunique() == 82
assert distribution["samples"].gt(0).all()

print("\nTELEMETRY DISTRIBUTION ANALYSIS PASSED.")
print("Saved:", output_path)