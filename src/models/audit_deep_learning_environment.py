from pathlib import Path
import importlib.util
import platform
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn

ROOT = Path(__file__).resolve().parents[2]

print("========== DEEP LEARNING ENVIRONMENT AUDIT ==========")
print("Python:", sys.version)
print("Platform:", platform.platform())
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("SciPy:", scipy.__version__)
print("Scikit-learn:", sklearn.__version__)

print("\n========== PYTORCH AVAILABILITY ==========")
torch_available = importlib.util.find_spec("torch") is not None
print("PyTorch installed:", torch_available)

if torch_available:
    import torch
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

print("\n========== SYSTEM RESOURCES ==========")
subprocess.run(["free", "-h"], check=True)
print("\nDisk:")
print(shutil.disk_usage(ROOT))

print("\n========== DATASET MEMORY-MAP CHECK ==========")
train_files = sorted((ROOT / "data/raw/train").glob("*.npy"))
test_files = sorted((ROOT / "data/raw/test").glob("*.npy"))

assert len(train_files) == 82
assert len(test_files) == 82

total_train = 0
total_test = 0

for path in train_files:
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    total_train += path.stat().st_size
    assert array.ndim == 2
    assert array.shape[1] in (25, 55)

for path in test_files:
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    total_test += path.stat().st_size
    assert array.ndim == 2
    assert array.shape[1] in (25, 55)

print("Training arrays:", len(train_files))
print("Test arrays:", len(test_files))
print("Training storage MB:", round(total_train / 1e6, 2))
print("Test storage MB:", round(total_test / 1e6, 2))
print("Memory-mapped loading: passed")

print("\nDEEP LEARNING ENVIRONMENT AUDIT PASSED.")