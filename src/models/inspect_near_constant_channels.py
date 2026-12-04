from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data/raw/train"
TEST = ROOT / "data/raw/test"

for channel in ["A-1", "R-1"]:
    train = np.load(
        TRAIN / f"{channel}.npy",
        mmap_mode="r",
        allow_pickle=False
    )[:, 0]

    test = np.load(
        TEST / f"{channel}.npy",
        mmap_mode="r",
        allow_pickle=False
    )[:, 0]

    print(f"\n========== {channel} ==========")

    for name, values in [("TRAIN", train), ("TEST", test)]:
        values = np.asarray(values, dtype=np.float64)

        print(f"\n{name}")
        print("Length:", len(values))
        print("Min:", np.min(values))
        print("Max:", np.max(values))
        print("Mean:", np.mean(values))
        print("Median:", np.median(values))
        print("Standard deviation:", np.std(values))
        print("Unique values:", len(np.unique(values)))
        print("First 10 values:", values[:10].tolist())

print("\nRAW CHANNEL INSPECTION PASSED.")