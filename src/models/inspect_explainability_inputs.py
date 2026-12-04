from pathlib import Path
import numpy as np
import torch

ROOT = Path("/mnt/d/Dev/Projects/NASA/SpacecraftAnomalyDetection")
DL = ROOT / "data/processed/deep_learning"
MODEL = ROOT / "models/deep_learning"
CHANNEL = "D-4"

print("========== SCORE ARCHIVE ==========")
score_path = DL / "test_scores" / f"{CHANNEL}.npz"
with np.load(score_path, allow_pickle=False) as data:
    for key in data.files:
        arr = np.asarray(data[key])
        if "score" in key:
            finite = arr[np.isfinite(arr)]
            print(f"{key}: shape={arr.shape}, finite={len(finite)}, "
                  f"min={finite.min():.6f}, median={np.median(finite):.6f}, "
                  f"p95={np.quantile(finite, .95):.6f}, "
                  f"p99={np.quantile(finite, .99):.6f}, "
                  f"max={finite.max():.6f}")
        else:
            print(f"{key}: {arr}")

print("\n========== LABEL MASK ==========")
label_path = ROOT / "data/processed/labels" / f"{CHANNEL}.npz"
with np.load(label_path, allow_pickle=False) as data:
    for key in data.files:
        arr = np.asarray(data[key])
        print(f"{key}: length={len(arr)}, positive={int(arr.sum())}, dtype={arr.dtype}")

print("\n========== RAW TEST TELEMETRY ==========")
raw_path = ROOT / "data/raw/test" / f"{CHANNEL}.npy"
raw = np.load(raw_path, mmap_mode="r")
print(f"Shape: {raw.shape}")
print(f"Telemetry min/max: {float(raw[:, 0].min()):.6f} / {float(raw[:, 0].max()):.6f}")
print(f"Finite telemetry: {bool(np.isfinite(raw[:, 0]).all())}")

print("\n========== CHECKPOINT STRUCTURE ==========")
for filename in ("lstm_predictor.pt", "lstm_autoencoder.pt"):
    path = MODEL / filename
    checkpoint = torch.load(path, map_location="cpu")
    print(f"\n{filename}")
    if isinstance(checkpoint, dict):
        print("Top-level keys:", list(checkpoint.keys()))
        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        if isinstance(state, dict):
            for key, value in state.items():
                if hasattr(value, "shape"):
                    print(f"  {key}: {tuple(value.shape)}")
    else:
        print("Checkpoint type:", type(checkpoint).__name__)

print("\nEXPLAINABILITY INPUT INSPECTION PASSED.")