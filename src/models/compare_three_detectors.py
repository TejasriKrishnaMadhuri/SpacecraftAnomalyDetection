from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data/interim"

FILES = {
    "Robust Z-Score": INTERIM / "baseline_robust_zscore_metrics.csv",
    "Local Median": INTERIM / "baseline_local_median_metrics.csv",
    "Isolation Forest": INTERIM / "baseline_isolation_forest_metrics.csv",
}

REQUIRED = {
    "channel",
    "true_positive",
    "false_positive",
    "false_negative",
    "precision",
    "recall",
    "f1",
}

print("========== THREE-DETECTOR COMPARISON ==========")

tables = {}

for detector, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(f"Missing experiment result: {path}")

    df = pd.read_csv(path)

    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(
            f"{detector} is missing required columns: {sorted(missing)}"
        )

    if df["channel"].duplicated().any():
        raise ValueError(f"Duplicate channels found in {detector}")

    if len(df) != 81:
        raise ValueError(
            f"{detector}: expected 81 channels, found {len(df)}"
        )

    tables[detector] = df.set_index("channel")

    print(f"{detector}: {len(df)} channels loaded")

# Ensure all detectors evaluated exactly the same channels.
reference_channels = set(tables["Robust Z-Score"].index)

for detector, df in tables.items():
    if set(df.index) != reference_channels:
        raise ValueError(
            f"Channel mismatch in {detector}"
        )

summary = []

for detector, df in tables.items():
    tp = int(df["true_positive"].sum())
    fp = int(df["false_positive"].sum())
    fn = int(df["false_negative"].sum())

    micro_precision = tp / (tp + fp) if tp + fp else 0.0
    micro_recall = tp / (tp + fn) if tp + fn else 0.0

    micro_f1 = (
        2 * micro_precision * micro_recall
        / (micro_precision + micro_recall)
        if micro_precision + micro_recall else 0.0
    )

    summary.append({
        "detector": detector,
        "channels_evaluated": len(df),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "macro_precision": float(df["precision"].mean()),
        "macro_recall": float(df["recall"].mean()),
        "macro_f1": float(df["f1"].mean()),
        "zero_f1_channels": int((df["f1"] == 0).sum()),
        "median_channel_f1": float(df["f1"].median()),
    })

summary_df = pd.DataFrame(summary)

summary_path = INTERIM / "three_detector_comparison.csv"
summary_df.to_csv(summary_path, index=False)

# Build a channel-by-channel F1 comparison.
channel_results = pd.DataFrame(index=sorted(reference_channels))

for detector, df in tables.items():
    channel_results[f"{detector}_f1"] = df["f1"]

f1_columns = [
    "Robust Z-Score_f1",
    "Local Median_f1",
    "Isolation Forest_f1",
]

values = channel_results[f1_columns].to_numpy()
best_values = values.max(axis=1)

winners = []

for row in values:
    maximum = row.max()
    matching = [
        f1_columns[i].replace("_f1", "")
        for i in range(len(f1_columns))
        if np.isclose(row[i], maximum, rtol=0, atol=1e-12)
    ]

    if len(matching) == 1:
        winners.append(matching[0])
    else:
        winners.append("Tie")

channel_results["best_f1"] = best_values
channel_results["winner"] = winners

winner_counts = channel_results["winner"].value_counts()

channel_path = INTERIM / "three_detector_channel_winners.csv"
channel_results.to_csv(channel_path, index_label="channel")

print("\n========== OVERALL RESULTS ==========")
print(
    summary_df[
        [
            "detector",
            "micro_precision",
            "micro_recall",
            "micro_f1",
            "macro_f1",
            "zero_f1_channels",
        ]
    ].to_string(index=False)
)

print("\n========== PER-CHANNEL WINNERS ==========")

for detector in ["Robust Z-Score", "Local Median", "Isolation Forest", "Tie"]:
    print(f"{detector}: {int(winner_counts.get(detector, 0))}")

print("\n========== TOP 10 CHANNELS BY BEST F1 ==========")
print(
    channel_results.sort_values("best_f1", ascending=False)
    .head(10)
    .to_string()
)

print("\n========== BEST OVERALL DETECTOR ==========")

best_micro = summary_df.loc[summary_df["micro_f1"].idxmax()]
best_macro = summary_df.loc[summary_df["macro_f1"].idxmax()]

print(
    f"Highest micro F1: {best_micro['detector']} "
    f"({best_micro['micro_f1']:.6f})"
)
print(
    f"Highest macro F1: {best_macro['detector']} "
    f"({best_macro['macro_f1']:.6f})"
)

print("\n========== OUTPUT FILES ==========")
print(summary_path)
print(channel_path)

assert len(summary_df) == 3
assert len(channel_results) == 81
assert int(winner_counts.sum()) == 81

print("\nTHREE-DETECTOR COMPARISON PASSED.")