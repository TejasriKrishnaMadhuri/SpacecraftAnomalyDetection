from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT / "data" / "raw" / "train"
OUTPUT_DIR = ROOT / "data" / "processed" / "deep_learning"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW = 64
STRIDE = 16
TRAIN_FRACTION = 0.70
SCALE_FLOOR = 0.05

train_windows = []
validation_windows = []
train_channels = []
validation_channels = []
metadata = []

def make_windows(values):
    windows = [
        values[start:start + WINDOW]
        for start in range(0, len(values) - WINDOW + 1, STRIDE)
    ]
    if not windows:
        return np.empty((0, WINDOW, 1), dtype=np.float32)
    return np.asarray(windows, dtype=np.float32).reshape(-1, WINDOW, 1)

for path in sorted(TRAIN_DIR.glob("*.npy")):
    array = np.load(path, mmap_mode="r")
    values = np.asarray(array[:, 0], dtype=np.float64)

    median = float(np.median(values))
    q25, q75 = np.percentile(values, [25, 75])
    mad = float(np.median(np.abs(values - median)))

    raw_scale = 1.4826 * mad
    scale_method = "MAD"

    if raw_scale <= 1e-8:
        raw_scale = float(q75 - q25) / 1.349
        scale_method = "IQR"

    if raw_scale <= 1e-8:
        raw_scale = float(np.std(values))
        scale_method = "STD"

    if raw_scale <= 1e-8:
        raw_scale = 1.0
        scale_method = "constant_fallback"

    scale = max(raw_scale, SCALE_FLOOR)
    if scale != raw_scale:
        scale_method += "_floor_0.05"

    normalized = ((values - median) / scale).astype(np.float32)

    split = int(len(normalized) * TRAIN_FRACTION)
    channel_train = make_windows(normalized[:split])
    channel_validation = make_windows(normalized[split:])

    if len(channel_train) == 0 or len(channel_validation) == 0:
        raise RuntimeError(
            f"Insufficient windows for {path.stem}: "
            f"train={len(channel_train)}, validation={len(channel_validation)}, "
            f"series_length={len(normalized)}"
        )

    train_windows.append(channel_train)
    validation_windows.append(channel_validation)
    train_channels.extend([path.stem] * len(channel_train))
    validation_channels.extend([path.stem] * len(channel_validation))

    metadata.append({
        "channel": path.stem,
        "rows": len(values),
        "split_row": split,
        "train_windows": len(channel_train),
        "validation_windows": len(channel_validation),
        "center": median,
        "raw_scale": raw_scale,
        "scale": scale,
        "scale_floor": SCALE_FLOOR,
        "scale_method": scale_method,
    })

    del array, values, normalized

X_train = np.concatenate(train_windows, axis=0)
X_validation = np.concatenate(validation_windows, axis=0)

assert X_train.ndim == 3 and X_train.shape[1:] == (WINDOW, 1)
assert X_validation.ndim == 3 and X_validation.shape[1:] == (WINDOW, 1)
assert np.isfinite(X_train).all()
assert np.isfinite(X_validation).all()

np.savez_compressed(
    OUTPUT_DIR / "train_windows.npz",
    X_train=X_train,
    X_validation=X_validation,
    train_channels=np.asarray(train_channels, dtype="U16"),
    validation_channels=np.asarray(validation_channels, dtype="U16"),
)

metadata_path = OUTPUT_DIR / "normalization_metadata.csv"
pd.DataFrame(metadata).to_csv(metadata_path, index=False)

print("Scale floor:", SCALE_FLOOR)
print("Chronological training fraction:", TRAIN_FRACTION)
print("Training windows:", len(X_train))
print("Validation windows:", len(X_validation))
print("Channels represented:", len(metadata))
print("Channels with scale floor:", sum(
    "_floor_0.05" in item["scale_method"] for item in metadata
))
print("Training maximum absolute value:", float(np.max(np.abs(X_train))))
print("Validation maximum absolute value:", float(np.max(np.abs(X_validation))))
print("Training values abs > 10:", int(np.sum(np.abs(X_train) > 10)))
print("Validation values abs > 10:", int(np.sum(np.abs(X_validation) > 10)))
print("Saved:", OUTPUT_DIR / "train_windows.npz")
print("Saved:", metadata_path)

assert len(metadata) == 82
assert all(item["train_windows"] > 0 and item["validation_windows"] > 0 for item in metadata)

print("\nCORRECTED WINDOW PREPARATION PASSED.")