from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "deep_learning"

data = np.load(DATA_DIR / "train_windows.npz")
metadata = pd.read_csv(DATA_DIR / "normalization_metadata.csv")

print("========== NORMALIZATION SCALE AUDIT ==========")
print(metadata["scale"].describe().to_string())
print("\nScale methods:")
print(metadata["scale_method"].value_counts().to_string())

print("\nSmallest normalization scales:")
print(metadata.nsmallest(12, "scale")[
    ["channel", "center", "scale", "scale_method"]
].to_string(index=False))

def summarize(values, channel_ids, split):
    rows = []
    for channel in np.unique(channel_ids):
        selected = values[channel_ids == channel].reshape(-1)
        rows.append({
            "channel": channel,
            "max_abs": float(np.max(np.abs(selected))),
            "p99_abs": float(np.percentile(np.abs(selected), 99)),
            "p999_abs": float(np.percentile(np.abs(selected), 99.9)),
            "count_abs_gt_10": int(np.sum(np.abs(selected) > 10)),
            "count_abs_gt_100": int(np.sum(np.abs(selected) > 100)),
            "finite": bool(np.isfinite(selected).all()),
        })
    result = pd.DataFrame(rows)
    print(f"\n========== {split} EXTREME CHANNELS ==========")
    print(result.sort_values("max_abs", ascending=False).head(15).to_string(index=False))
    print("Total values:", values.size)
    print("Overall max absolute:", float(np.max(np.abs(values))))
    print("Values abs > 10:", int(np.sum(np.abs(values) > 10)))
    print("Values abs > 100:", int(np.sum(np.abs(values) > 100)))
    return result

train = summarize(data["X_train"], data["train_channels"], "TRAIN")
validation = summarize(
    data["X_validation"],
    data["validation_channels"],
    "VALIDATION",
)

train.to_csv(DATA_DIR / "training_window_extreme_audit.csv", index=False)
validation.to_csv(DATA_DIR / "validation_window_extreme_audit.csv", index=False)

print("\nAudit files saved:", DATA_DIR)
print("\nDEEP LEARNING NORMALIZATION AUDIT COMPLETED.")