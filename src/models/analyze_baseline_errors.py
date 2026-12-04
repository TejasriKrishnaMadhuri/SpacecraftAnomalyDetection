from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data/interim/baseline_robust_zscore_metrics.csv"
OUTPUT = ROOT / "data/interim/baseline_error_analysis.csv"

df = pd.read_csv(INPUT)

assert len(df) == 81, f"Expected 81 channels, found {len(df)}"

total_tp = int(df["true_positive"].sum())
total_fp = int(df["false_positive"].sum())
total_fn = int(df["false_negative"].sum())

micro_precision = total_tp / (total_tp + total_fp)
micro_recall = total_tp / (total_tp + total_fn)
micro_f1 = (
    2 * micro_precision * micro_recall
    / (micro_precision + micro_recall)
)

macro_precision = df["precision"].mean()
macro_recall = df["recall"].mean()
macro_f1 = df["f1"].mean()

df["false_positive_rate_of_predictions"] = (
    df["false_positive"]
    / df["predicted_anomaly_steps"].replace(0, pd.NA)
).fillna(0)

df["missed_anomaly_rate"] = (
    df["false_negative"]
    / df["actual_anomaly_steps"].replace(0, pd.NA)
).fillna(0)

df["predicted_vs_actual_ratio"] = (
    df["predicted_anomaly_steps"]
    / df["actual_anomaly_steps"].replace(0, pd.NA)
).fillna(0)

print("========== BASELINE ERROR ANALYSIS ==========")

print("\n========== MICRO VS MACRO METRICS ==========")
print(f"Micro precision: {micro_precision:.6f}")
print(f"Micro recall:    {micro_recall:.6f}")
print(f"Micro F1:        {micro_f1:.6f}")
print(f"Macro precision: {macro_precision:.6f}")
print(f"Macro recall:    {macro_recall:.6f}")
print(f"Macro F1:        {macro_f1:.6f}")

print("\n========== CHANNEL SCORE DISTRIBUTION ==========")
print("Zero-F1 channels:", int((df["f1"] == 0).sum()))
print("Perfect-F1 channels:", int((df["f1"] == 1).sum()))
print("Median channel F1:", f"{df['f1'].median():.6f}")

print("\n========== MOST FALSE POSITIVES ==========")
print(
    df.sort_values("false_positive", ascending=False)[
        ["channel", "false_positive", "true_positive",
         "predicted_anomaly_steps", "f1"]
    ].head(10).to_string(index=False)
)

print("\n========== MOST MISSED ANOMALIES ==========")
print(
    df.sort_values("false_negative", ascending=False)[
        ["channel", "false_negative", "actual_anomaly_steps",
         "recall", "f1"]
    ].head(10).to_string(index=False)
)

print("\n========== ZERO-F1 CHANNELS ==========")
print(
    df[df["f1"] == 0][
        ["channel", "scale_method", "threshold",
         "predicted_anomaly_steps", "actual_anomaly_steps",
         "false_positive", "false_negative"]
    ].to_string(index=False)
)

print("\n========== RESULTS BY SCALE METHOD ==========")
grouped = df.groupby("scale_method").agg(
    channels=("channel", "count"),
    mean_f1=("f1", "mean"),
    total_false_positives=("false_positive", "sum"),
    total_false_negatives=("false_negative", "sum"),
)

print(grouped.to_string())

df.to_csv(OUTPUT, index=False)

print("\nBASELINE ERROR ANALYSIS PASSED.")
print("Saved:", OUTPUT)