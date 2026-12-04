from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from label_utils import parse_intervals, parse_classes, build_channel_masks

ROOT = Path(__file__).resolve().parents[2]
LABEL_FILE = ROOT / "data/raw/labels/labeled_anomalies.csv"
OUTPUT_DIR = ROOT / "data/processed/labels"

df = pd.read_csv(LABEL_FILE)
manifest = pd.read_csv(OUTPUT_DIR / "label_manifest.csv")

grouped = defaultdict(list)

for _, row in df.iterrows():
    grouped[row["chan_id"]].append((
        parse_intervals(row["anomaly_sequences"]),
        parse_classes(row["class"]),
    ))

npz_files = list(OUTPUT_DIR.glob("*.npz"))

assert len(manifest) == 81, "Manifest must contain 81 channels."
assert len(npz_files) == 81, "Expected exactly 81 NPZ files."
assert set(manifest["chan_id"]) == set(grouped), "Manifest channel mismatch."

verified = 0
total_anomaly_steps = 0

for channel, records in grouped.items():
    path = OUTPUT_DIR / f"{channel}.npz"
    assert path.exists(), f"Missing file: {channel}"

    expected = build_channel_masks(
        records,
        int(manifest.loc[
            manifest["chan_id"] == channel, "num_values"
        ].iloc[0])
    )

    with np.load(path, allow_pickle=False) as saved:
        assert set(saved.files) == {
            "is_anomaly",
            "is_point_anomaly",
            "is_contextual_anomaly",
        }, f"Unexpected arrays in {channel}"

        for name in expected:
            actual = saved[name]

            assert actual.ndim == 1, f"Invalid dimensions: {channel}/{name}"
            assert actual.dtype == np.uint8, f"Invalid dtype: {channel}/{name}"
            assert np.isin(actual, [0, 1]).all(), f"Non-binary mask: {channel}/{name}"
            assert np.array_equal(actual, expected[name]), (
                f"Saved mask differs from source annotations: {channel}/{name}"
            )

        total_anomaly_steps += int(saved["is_anomaly"].sum())

    verified += 1

assert verified == 81
assert total_anomaly_steps == 63738
assert "T-10" not in grouped

print("Independently reopened and verified channels:", verified)
print("Verified NPZ files:", len(npz_files))
print("Verified anomaly time steps:", total_anomaly_steps)
print("All masks match original CSV annotations.")
print("All masks contain only binary uint8 values.")
print("T-10 correctly remains unlabelled.")
print("P-2 saved anomaly steps:", int(
    np.load(OUTPUT_DIR / "P-2.npz")["is_anomaly"].sum()
))

print("\nINDEPENDENT PROCESSED LABEL VERIFICATION PASSED.")