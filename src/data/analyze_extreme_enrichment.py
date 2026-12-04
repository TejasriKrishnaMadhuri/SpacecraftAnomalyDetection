from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = ROOT / "data/raw/test"
LABEL_DIR = ROOT / "data/processed/labels"
OUTPUT_DIR = ROOT / "data/interim"

results = []

for path in sorted(TEST_DIR.glob("*.npy")):
    channel = path.stem
    label_path = LABEL_DIR / f"{channel}.npz"

    if not label_path.exists():
        continue

    array = np.load(path, mmap_mode="r", allow_pickle=False)
    telemetry = array[:, 0]

    with np.load(label_path, allow_pickle=False) as labels:
        anomaly = labels["is_anomaly"].astype(bool)

    if len(telemetry) != len(anomaly):
        raise ValueError(f"Length mismatch: {channel}")

    extreme = (telemetry < -1) | (telemetry > 1)

    anomaly_steps = int(anomaly.sum())
    outside_steps = int((~anomaly).sum())

    extreme_inside = int((extreme & anomaly).sum())
    extreme_outside = int((extreme & ~anomaly).sum())

    inside_rate = (
        extreme_inside / anomaly_steps
        if anomaly_steps else np.nan
    )

    outside_rate = (
        extreme_outside / outside_steps
        if outside_steps else np.nan
    )

    enrichment = (
        inside_rate / outside_rate
        if outside_rate and not np.isnan(inside_rate)
        else np.nan
    )

    results.append({
        "channel": channel,
        "total_steps": len(telemetry),
        "anomaly_steps": anomaly_steps,
        "outside_annotation_steps": outside_steps,
        "extreme_inside": extreme_inside,
        "extreme_outside": extreme_outside,
        "extreme_rate_inside": inside_rate,
        "extreme_rate_outside": outside_rate,
        "extreme_enrichment_ratio": enrichment,
    })

    del array, telemetry

result = pd.DataFrame(results)

output_path = OUTPUT_DIR / "extreme_value_enrichment.csv"
result.to_csv(output_path, index=False)

total_anomaly = int(result["anomaly_steps"].sum())
total_outside = int(result["outside_annotation_steps"].sum())
total_inside_extreme = int(result["extreme_inside"].sum())
total_outside_extreme = int(result["extreme_outside"].sum())

overall_inside_rate = total_inside_extreme / total_anomaly
overall_outside_rate = total_outside_extreme / total_outside

print("========== EXTREME-VALUE ENRICHMENT ==========")
print("Labelled channels:", len(result))
print("Total anomaly steps:", total_anomaly)
print("Total steps outside annotations:", total_outside)

print("\nExtreme values inside annotations:", total_inside_extreme)
print("Extreme values outside annotations:", total_outside_extreme)

print("\nExtreme-value rate inside annotations:",
      f"{overall_inside_rate:.4%}")

print("Extreme-value rate outside annotations:",
      f"{overall_outside_rate:.4%}")

print("Overall enrichment ratio:",
      f"{overall_inside_rate / overall_outside_rate:.4f}")

print("\nChannels with strongest enrichment:")
print(
    result.dropna(subset=["extreme_enrichment_ratio"])
    .sort_values("extreme_enrichment_ratio", ascending=False)
    [["channel", "extreme_rate_inside",
      "extreme_rate_outside", "extreme_enrichment_ratio"]]
    .head(10).to_string(index=False)
)

print("\nChannels with weakest enrichment:")
print(
    result.dropna(subset=["extreme_enrichment_ratio"])
    .sort_values("extreme_enrichment_ratio")
    [["channel", "extreme_rate_inside",
      "extreme_rate_outside", "extreme_enrichment_ratio"]]
    .head(10).to_string(index=False)
)

assert len(result) == 81
assert total_inside_extreme == 1486
assert total_outside_extreme == 4071

print("\nEXTREME-VALUE ENRICHMENT ANALYSIS PASSED.")
print("Saved:", output_path)