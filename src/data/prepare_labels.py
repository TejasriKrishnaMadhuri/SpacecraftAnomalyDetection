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
OUTPUT_DIR = ROOT / "data/processed/labels"

df = pd.read_csv(LABEL_FILE)
grouped = defaultdict(list)

for _, row in df.iterrows():
    channel = row["chan_id"]
    intervals = parse_intervals(row["anomaly_sequences"])
    classes = parse_classes(row["class"])

    if len(intervals) != len(classes):
        raise ValueError(f"Interval/class mismatch: {channel}")

    grouped[channel].append(
        (intervals, classes, row["spacecraft"], int(row["num_values"]))
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

manifest = []

for channel, records in sorted(grouped.items()):
    lengths = {record[3] for record in records}
    spacecrafts = {record[2] for record in records}

    if len(lengths) != 1 or len(spacecrafts) != 1:
        raise ValueError(f"Inconsistent metadata: {channel}")

    num_values = lengths.pop()
    spacecraft = spacecrafts.pop()
    test_path = TEST_DIR / f"{channel}.npy"

    if not test_path.exists():
        raise FileNotFoundError(test_path)

    telemetry = np.load(test_path, mmap_mode="r", allow_pickle=False)

    if telemetry.shape[0] != num_values:
        raise ValueError(f"Test length mismatch: {channel}")

    mask_records = [
        (intervals, classes)
        for intervals, classes, _, _ in records
    ]

    masks = build_channel_masks(mask_records, num_values)

    combined = np.maximum(
        masks["is_point_anomaly"],
        masks["is_contextual_anomaly"],
    )

    if not np.array_equal(masks["is_anomaly"], combined):
        raise ValueError(f"Mask consistency failure: {channel}")

    output_path = OUTPUT_DIR / f"{channel}.npz"

    np.savez_compressed(
        output_path,
        is_anomaly=masks["is_anomaly"],
        is_point_anomaly=masks["is_point_anomaly"],
        is_contextual_anomaly=masks["is_contextual_anomaly"],
    )

    manifest.append({
        "chan_id": channel,
        "spacecraft": spacecraft,
        "num_values": num_values,
        "source_records": len(records),
        "anomaly_sequences": sum(len(r[0]) for r in records),
        "point_timesteps": int(masks["is_point_anomaly"].sum()),
        "contextual_timesteps": int(masks["is_contextual_anomaly"].sum()),
        "anomaly_timesteps": int(masks["is_anomaly"].sum()),
        "label_file": output_path.name,
    })

manifest_df = pd.DataFrame(manifest)
manifest_path = OUTPUT_DIR / "label_manifest.csv"
manifest_df.to_csv(manifest_path, index=False)

print("Processed labelled channels:", len(manifest_df))
print("Generated NPZ files:", len(list(OUTPUT_DIR.glob("*.npz"))))
print("Manifest:", manifest_path)
print("Total source anomaly sequences:", manifest_df["anomaly_sequences"].sum())
print("Total unique anomalous channel-time steps:", manifest_df["anomaly_timesteps"].sum())
print("P-2 anomaly timesteps:", int(
    manifest_df.loc[manifest_df["chan_id"] == "P-2", "anomaly_timesteps"].iloc[0]
))
print("T-10 included:", "T-10" in set(manifest_df["chan_id"]))

assert len(manifest_df) == 81
assert len(list(OUTPUT_DIR.glob("*.npz"))) == 81
assert manifest_df["anomaly_sequences"].sum() == 105
assert "T-10" not in set(manifest_df["chan_id"])

print("\nPROCESSED LABEL GENERATION PASSED.")