from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = ROOT / "data/raw/test"
LABEL_DIR = ROOT / "data/processed/labels"
OUTPUT_DIR = ROOT / "data/interim"

rows = []

for path in sorted(TEST_DIR.glob("*.npy")):
    channel = path.stem

    array = np.load(path, mmap_mode="r", allow_pickle=False)
    telemetry = array[:, 0]

    extreme_mask = (telemetry < -1) | (telemetry > 1)

    extreme_count = int(extreme_mask.sum())

    label_path = LABEL_DIR / f"{channel}.npz"

    if label_path.exists():
        with np.load(label_path, allow_pickle=False) as labels:
            anomaly_mask = labels["is_anomaly"].astype(bool)

        if len(anomaly_mask) != len(telemetry):
            raise ValueError(f"Label length mismatch: {channel}")

        extreme_inside = int(
            np.logical_and(extreme_mask, anomaly_mask).sum()
        )
        extreme_outside = int(
            np.logical_and(extreme_mask, ~anomaly_mask).sum()
        )
        label_status = "labelled"
    else:
        extreme_inside = None
        extreme_outside = None
        label_status = "unlabelled"

    maximum_index = int(np.argmax(telemetry))
    maximum_value = float(telemetry[maximum_index])

    rows.append({
        "channel": channel,
        "label_status": label_status,
        "extreme_values": extreme_count,
        "extreme_inside_anomaly": extreme_inside,
        "extreme_outside_anomaly": extreme_outside,
        "maximum_value": maximum_value,
        "maximum_index": maximum_index,
    })

    del array, telemetry

result = pd.DataFrame(rows)
output_path = OUTPUT_DIR / "extreme_value_label_comparison.csv"
result.to_csv(output_path, index=False)

labelled = result[result["label_status"] == "labelled"]
unlabelled = result[result["label_status"] == "unlabelled"]

inside_total = int(labelled["extreme_inside_anomaly"].sum())
outside_total = int(labelled["extreme_outside_anomaly"].sum())
unlabelled_total = int(unlabelled["extreme_values"].sum())

print("========== EXTREME VALUE / LABEL COMPARISON ==========")
print("Test channels:", len(result))
print("Labelled channels:", len(labelled))
print("Unlabelled channels:", len(unlabelled))
print("Total extreme values:", int(result["extreme_values"].sum()))
print("Extreme values inside labelled anomalies:", inside_total)
print("Extreme values outside labelled anomalies:", outside_total)
print("Extreme values in unlabelled channels:", unlabelled_total)

print("\nChannels with most extreme values:")
print(
    result.sort_values("extreme_values", ascending=False)
    [["channel", "label_status", "extreme_values",
      "extreme_inside_anomaly", "extreme_outside_anomaly"]]
    .head(15).to_string(index=False)
)

m6 = result[result["channel"] == "M-6"].iloc[0]

print("\nM-6 maximum:")
print("Value:", m6["maximum_value"])
print("Time-step index:", m6["maximum_index"])
print("Inside labelled anomaly:",
      bool(np.load(LABEL_DIR / "M-6.npz")["is_anomaly"][m6["maximum_index"]]))

assert len(result) == 82
assert len(labelled) == 81
assert len(unlabelled) == 1
assert unlabelled.iloc[0]["channel"] == "T-10"
assert inside_total + outside_total + unlabelled_total == int(
    result["extreme_values"].sum()
)

print("\nEXTREME VALUE COMPARISON PASSED.")
print("Saved:", output_path)