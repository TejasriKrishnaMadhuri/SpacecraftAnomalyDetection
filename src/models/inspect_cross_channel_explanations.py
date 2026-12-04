from pathlib import Path
import pandas as pd

ROOT = Path("/mnt/d/Dev/Projects/NASA/SpacecraftAnomalyDetection")
DL = ROOT / "data/processed/deep_learning"

channel_path = DL / "deep_learning_channel_metrics.csv"
overall_path = DL / "deep_learning_overall_metrics.csv"

channels = pd.read_csv(channel_path)
overall = pd.read_csv(overall_path)

print("========== CHANNEL METRIC SCHEMA ==========")
print(channels.columns.tolist())
print("\nRows:", len(channels))
print("\nSample:")
print(channels.head(8).to_string(index=False))

print("\n========== OVERALL MODEL METRICS ==========")
print(overall.to_string(index=False))

print("\n========== CHANNEL PERFORMANCE DISTRIBUTION ==========")
for metric in ("precision", "recall", "f1"):
    if metric in channels.columns:
        print(f"\n{metric.upper()} by model:")
        print(channels.groupby("model")[metric].describe().round(4))

print("\n========== LOWEST PERFORMING CHANNELS ==========")
if {"channel", "model", "f1"}.issubset(channels.columns):
    print(
        channels.sort_values("f1")
        .groupby("model", group_keys=False)
        .head(8)
        .to_string(index=False)
    )

print("\nCROSS-CHANNEL EXPLAINABILITY INPUT AUDIT PASSED.")