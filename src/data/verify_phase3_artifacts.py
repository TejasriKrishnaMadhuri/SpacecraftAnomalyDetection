from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

TRAIN_DIR = ROOT / "data/raw/train"
TEST_DIR = ROOT / "data/raw/test"
LABEL_DIR = ROOT / "data/processed/labels"
INTERIM_DIR = ROOT / "data/interim"
POLICY = ROOT / "docs/PREPROCESSING_POLICY.md"

print("========== PHASE 3 INTEGRITY VERIFICATION ==========")

train_files = sorted(TRAIN_DIR.glob("*.npy"))
test_files = sorted(TEST_DIR.glob("*.npy"))
label_files = sorted(LABEL_DIR.glob("*.npz"))

assert len(train_files) == 82, f"Expected 82 train files, found {len(train_files)}"
assert len(test_files) == 82, f"Expected 82 test files, found {len(test_files)}"
assert len(label_files) == 81, f"Expected 81 processed label files, found {len(label_files)}"

train_ids = {p.stem for p in train_files}
test_ids = {p.stem for p in test_files}

assert train_ids == test_ids, "Train/test channel IDs do not match."

checked_values = 0

for train_path in train_files:
    channel = train_path.stem
    test_path = TEST_DIR / f"{channel}.npy"

    train = np.load(train_path, mmap_mode="r", allow_pickle=False)
    test = np.load(test_path, mmap_mode="r", allow_pickle=False)

    assert train.ndim == 2 and test.ndim == 2
    assert train.shape[1] == test.shape[1], f"Feature width mismatch: {channel}"
    assert train.shape[0] > 0 and test.shape[0] > 0

    for array in (train, test):
        for start in range(0, array.shape[0], 100000):
            batch = array[start:start + 100000]
            assert np.isfinite(batch).all(), f"Non-finite values in {channel}"
            checked_values += batch.size

    del train, test

print("Raw train arrays:", len(train_files))
print("Raw test arrays:", len(test_files))
print("Matching channel IDs: PASSED")
print("Matching feature widths: PASSED")
print("Finite raw values checked:", f"{checked_values:,}")

assert (ROOT / "data/interim/scaling_method_comparison.csv").exists()
assert (ROOT / "data/interim/scaling_low_variation_raw_audit.csv").exists()

scaling = pd.read_csv(INTERIM_DIR / "scaling_method_comparison.csv")
raw_audit = pd.read_csv(INTERIM_DIR / "scaling_low_variation_raw_audit.csv")

assert len(scaling) == 82
assert len(raw_audit) == 8
assert scaling["channel"].nunique() == 82

print("Processed label files:", len(label_files))
print("Scaling comparison records:", len(scaling))
print("Low-variation audit records:", len(raw_audit))

assert POLICY.exists()
policy_text = POLICY.read_text(encoding="utf-8")
assert policy_text.count("## Scaling Experiment - 2026-11-29") == 1

print("Preprocessing policy: PASSED")
print("\nPHASE 3 ARTIFACT INTEGRITY CHECK PASSED.")