from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/interim"

robust = pd.read_csv(DATA_DIR / "baseline_robust_zscore_metrics.csv")
local = pd.read_csv(DATA_DIR / "baseline_local_median_metrics.csv")

comparison = robust.merge(
    local,
    on="channel",
    suffixes=("_robust", "_local"),
    validate="one_to_one",
)

assert len(comparison) == 81

comparison["f1_difference"] = (
    comparison["f1_robust"] - comparison["f1_local"]
)

comparison["winner"] = comparison["f1_difference"].apply(
    lambda x: (
        "Robust Z-Score" if x > 1e-12
        else "Local Median" if x < -1e-12
        else "Tie"
    )
)

def micro_metrics(df, suffix):
    tp = int(df[f"true_positive_{suffix}"].sum())
    fp = int(df[f"false_positive_{suffix}"].sum())
    fn = int(df[f"false_negative_{suffix}"].sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
        "macro_precision": df[f"precision_{suffix}"].mean(),
        "macro_recall": df[f"recall_{suffix}"].mean(),
        "macro_f1": df[f"f1_{suffix}"].mean(),
        "zero_f1_channels": int((df[f"f1_{suffix}"] == 0).sum()),
    }

robust_metrics = micro_metrics(comparison, "robust")
local_metrics = micro_metrics(comparison, "local")

print("========== FORMAL BASELINE COMPARISON ==========")

print("\nROBUST Z-SCORE")
for key, value in robust_metrics.items():
    print(f"{key}: {value:.6f}" if isinstance(value, float) else f"{key}: {value}")

print("\nLOCAL MEDIAN")
for key, value in local_metrics.items():
    print(f"{key}: {value:.6f}" if isinstance(value, float) else f"{key}: {value}")

print("\n========== CHANNEL-LEVEL WINNERS ==========")
print(comparison["winner"].value_counts().to_string())

print("\n========== CHANNELS WHERE LOCAL MEDIAN WINS ==========")
print(
    comparison[comparison["winner"] == "Local Median"][
        ["channel", "f1_robust", "f1_local", "f1_difference"]
    ].sort_values("f1_local", ascending=False).to_string(index=False)
)

print("\n========== LARGEST ROBUST Z-SCORE ADVANTAGES ==========")
print(
    comparison.sort_values("f1_difference", ascending=False)[
        ["channel", "f1_robust", "f1_local", "f1_difference"]
    ].head(10).to_string(index=False)
)

print("\n========== LARGEST LOCAL MEDIAN ADVANTAGES ==========")
print(
    comparison.sort_values("f1_difference")[
        ["channel", "f1_robust", "f1_local", "f1_difference"]
    ].head(10).to_string(index=False)
)

output = DATA_DIR / "baseline_detector_comparison.csv"
comparison.to_csv(output, index=False)

print("\nBASELINE DETECTOR COMPARISON PASSED.")
print("Saved:", output)