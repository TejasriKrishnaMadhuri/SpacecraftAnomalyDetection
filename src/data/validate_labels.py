from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from label_utils import (
    parse_intervals,
    parse_classes,
    build_channel_masks,
)

ROOT = Path(__file__).resolve().parents[2]
LABEL_FILE = ROOT / "data/raw/labels/labeled_anomalies.csv"
TEST_DIR = ROOT / "data/raw/test"

df = pd.read_csv(LABEL_FILE)

grouped = defaultdict(list)
sequence_count = 0
point_sequences = 0
contextual_sequences = 0
overlap_timesteps = 0

for _, row in df.iterrows():
    channel = row["chan_id"]
    intervals = parse_intervals(row["anomaly_sequences"])
    classes = parse_classes(row["class"])

    if len(intervals) != len(classes):
        raise ValueError(f"Interval/class mismatch: {channel}")

    if int(row["num_values"]) <= 0:
        raise ValueError(f"Invalid sequence length: {channel}")

    for label in classes:
        sequence_count += 1
        if label == "point":
            point_sequences += 1
        elif label == "contextual":
            contextual_sequences += 1

    grouped[channel].append(
        (intervals, classes, int(row["num_values"]))
    )

labelled_channels = set(grouped)
test_files = {p.stem: p for p in TEST_DIR.glob("*.npy")}
test_channels = set(test_files)

if labelled_channels - test_channels:
    raise ValueError(
        f"Missing test files: {labelled_channels - test_channels}"
    )

results = {}

for channel, records in grouped.items():
    lengths = {record[2] for record in records}

    if len(lengths) != 1:
        raise ValueError(f"Inconsistent num_values: {channel}")

    num_values = lengths.pop()
    array = np.load(
        test_files[channel],
        mmap_mode="r",
        allow_pickle=False,
    )

    if array.shape[0] != num_values:
        raise ValueError(
            f"Length mismatch for {channel}: "
            f"CSV={num_values}, array={array.shape[0]}"
        )

    mask_records = [
        (intervals, classes)
        for intervals, classes, _ in records
    ]

    masks = build_channel_masks(mask_records, num_values)

    combined = np.maximum(
        masks["is_point_anomaly"],
        masks["is_contextual_anomaly"],
    )

    if not np.array_equal(masks["is_anomaly"], combined):
        raise ValueError(f"Combined mask mismatch: {channel}")

    overlap = np.logical_and(
        masks["is_point_anomaly"],
        masks["is_contextual_anomaly"],
    ).sum()

    overlap_timesteps += int(overlap)

    results[channel] = {
        "anomaly_steps": int(masks["is_anomaly"].sum()),
        "point_steps": int(masks["is_point_anomaly"].sum()),
        "contextual_steps": int(masks["is_contextual_anomaly"].sum()),
    }

unlabelled_channels = test_channels - labelled_channels

print("Label records:", len(df))
print("Unique labelled channels:", len(labelled_channels))
print("Test channels:", len(test_channels))
print("Unlabelled test channels:", sorted(unlabelled_channels))
print("Anomaly sequences:", sequence_count)
print("Point sequences:", point_sequences)
print("Contextual sequences:", contextual_sequences)
print("Validated labelled channels:", len(results))
print("Cross-class overlapping timesteps:", overlap_timesteps)
print("P-2 combined anomaly timesteps:", results["P-2"]["anomaly_steps"])
print("P-2 point timesteps:", results["P-2"]["point_steps"])
print("P-2 contextual timesteps:", results["P-2"]["contextual_steps"])

assert len(df) == 82
assert len(labelled_channels) == 81
assert len(test_channels) == 82
assert sequence_count == 105
assert point_sequences == 62
assert contextual_sequences == 43
assert len(results) == 81
assert unlabelled_channels == {"T-10"}

print("\nALL DATASET LABEL VALIDATION CHECKS PASSED.")