from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT / "data" / "raw" / "train"
WINDOW = 64
STRIDE = 16
MAX_WINDOWS_PER_CHANNEL = 1000

rows = []

for path in sorted(TRAIN_DIR.glob("*.npy")):
    array = np.load(path, mmap_mode="r")
    telemetry = array[:, 0]

    median = float(np.median(telemetry))
    q25, q75 = np.percentile(telemetry, [25, 75])
    mad = float(np.median(np.abs(telemetry - median)))
    scale = 1.4826 * mad

    if scale <= 1e-8:
        scale = float(q75 - q25) / 1.349
    if scale <= 1e-8:
        scale = float(np.std(telemetry))
    if scale <= 1e-8:
        scale = 1.0

    available = max(0, (len(telemetry) - WINDOW) // STRIDE + 1)
    selected = min(available, MAX_WINDOWS_PER_CHANNEL)

    rows.append({
        "channel": path.stem,
        "rows": len(telemetry),
        "features": array.shape[1],
        "median": median,
        "robust_scale": scale,
        "constant_or_near_constant": bool(np.std(telemetry) <= 1e-8),
        "available_windows": available,
        "selected_windows": selected,
    })

    del array, telemetry

df = pd.DataFrame(rows)
output = ROOT / "data" / "interim" / "deep_learning_window_audit.csv"
df.to_csv(output, index=False)

print("Training channels:", len(df))
print("Window length:", WINDOW)
print("Window stride:", STRIDE)
print("Maximum windows per channel:", MAX_WINDOWS_PER_CHANNEL)
print("Available windows:", int(df["available_windows"].sum()))
print("Selected windows:", int(df["selected_windows"].sum()))
print("Estimated float32 input size (MiB):", round(
    df["selected_windows"].sum() * WINDOW * 4 / (1024 ** 2), 2
))
print("Constant/near-constant training channels:", int(
    df["constant_or_near_constant"].sum()
))
print("Shortest training series:", int(df["rows"].min()))
print("Longest training series:", int(df["rows"].max()))
print("Audit saved:", output)

assert len(df) == 82
assert (df["selected_windows"] > 0).all()
assert np.isfinite(df[["median", "robust_scale"]].to_numpy()).all()
assert (df["robust_scale"] > 0).all()

print("\nTRAINING-WINDOW AUDIT PASSED.")