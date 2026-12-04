from pathlib import Path
import pandas as pd

root = Path("/mnt/d/Dev/Projects/NASA/SpacecraftAnomalyDetection")
path = root / "data/interim/baseline_robust_zscore_metrics.csv"

df = pd.read_csv(path)

print("Available columns:")
print(df.columns.tolist())

print("\nProblem channels:")
print(df[df["channel"].isin(["A-1", "R-1"])].to_string(index=False))