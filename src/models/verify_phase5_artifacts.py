from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path("/mnt/d/Dev/Projects/NASA/SpacecraftAnomalyDetection")
DL = ROOT / "data/processed/deep_learning"
SCORE_DIR = DL / "test_scores"
LABEL_DIR = ROOT / "data/processed/labels"
MODEL_DIR = ROOT / "models/deep_learning"
DOC = ROOT / "docs/PHASE5_DEEP_LEARNING.md"

checks = []

def passed(name, detail):
    checks.append((name, True, detail))
    print(f"[PASS] {name}: {detail}")

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

# 1. Required model and documentation artifacts.
for filename in (
    "lstm_predictor.pt",
    "lstm_autoencoder.pt",
    "training_history.csv",
):
    path = MODEL_DIR / filename
    require(path.is_file() and path.stat().st_size > 0,
            f"Missing or empty model artifact: {path}")
    passed(filename, f"{path.stat().st_size:,} bytes")

require(DOC.is_file() and DOC.stat().st_size > 0,
        f"Missing Phase 5 documentation: {DOC}")
passed("Phase 5 documentation", f"{DOC.stat().st_size:,} bytes")

# 2. Prepared training windows and normalization metadata.
windows_path = DL / "train_windows.npz"
require(windows_path.is_file(), f"Missing {windows_path}")

with np.load(windows_path, allow_pickle=False) as data:
    require({"X_train", "X_validation", "train_channels",
             "validation_channels"}.issubset(data.files),
            f"Unexpected window archive keys: {data.files}")
    x_train = data["X_train"]
    x_val = data["X_validation"]
    train_channels = data["train_channels"]
    val_channels = data["validation_channels"]

    require(x_train.ndim == 3 and x_train.shape[1:] == (64, 1),
            f"Unexpected training window shape: {x_train.shape}")
    require(x_val.ndim == 3 and x_val.shape[1:] == (64, 1),
            f"Unexpected validation window shape: {x_val.shape}")
    require(np.isfinite(x_train).all() and np.isfinite(x_val).all(),
            "Non-finite values found in prepared windows")
    require(len(train_channels) == len(x_train),
            "Training channel index count does not match windows")
    require(len(val_channels) == len(x_val),
            "Validation channel index count does not match windows")

passed("Prepared windows",
       f"train={x_train.shape}, validation={x_val.shape}")

metadata_path = DL / "normalization_metadata.csv"
require(metadata_path.is_file(), "Normalization metadata CSV is missing")
metadata = pd.read_csv(metadata_path)
require(len(metadata) == 82, f"Expected 82 metadata rows, found {len(metadata)}")
require(metadata["channel"].nunique() == 82,
        "Normalization metadata channel IDs are not unique")
require(np.isfinite(metadata["center"]).all()
        and np.isfinite(metadata["scale"]).all(),
        "Non-finite normalization parameters")
require((metadata["scale"] >= 0.05).all(),
        "A normalization scale is below the configured 0.05 floor")
passed("Normalization metadata",
       f"{len(metadata)} unique channels; minimum scale={metadata['scale'].min():.5f}")

# 3. Test-score coverage and score-array integrity.
test_files = sorted((ROOT / "data/raw/test").glob("*.npy"))
score_files = sorted(SCORE_DIR.glob("*.npz"))
require(len(test_files) == 82, f"Expected 82 test arrays, found {len(test_files)}")
require(len(score_files) == 82, f"Expected 82 score files, found {len(score_files)}")

test_lengths = {p.stem: np.load(p, mmap_mode="r").shape[0] for p in test_files}
score_stems = {p.stem for p in score_files}
require(score_stems == set(test_lengths),
        "Test-score filenames do not exactly match test-channel filenames")

sample_keys = None
for path in score_files:
    with np.load(path, allow_pickle=False) as data:
        if sample_keys is None:
            sample_keys = list(data.files)

        score_keys = [key for key in data.files if "score" in key.lower()]
        require(score_keys, f"No score arrays found in {path.name}")

        for key in score_keys:
            arr = np.asarray(data[key])
            require(arr.ndim == 1, f"{path.name}:{key} is not one-dimensional")
            require(len(arr) == test_lengths[path.stem],
                    f"{path.name}:{key} length {len(arr)} != telemetry length {test_lengths[path.stem]}")
            require(not np.isinf(arr).any(),
                    f"Infinite score values in {path.name}:{key}")
            require(np.isfinite(arr).any(),
                    f"No finite score values in {path.name}:{key}")

        for key in data.files:
            if "threshold" in key.lower():
                threshold = np.asarray(data[key])
                require(np.isfinite(threshold).all(),
                        f"Non-finite threshold in {path.name}:{key}")

passed("Test score files",
       f"{len(score_files)} channels; score archive keys={sample_keys}")

# 4. Label coverage.
label_files = sorted(LABEL_DIR.glob("*.npz"))
require(len(label_files) == 81,
        f"Expected 81 labelled-channel masks, found {len(label_files)}")
label_stems = {p.stem for p in label_files}
require("T-10" not in label_stems,
        "T-10 unexpectedly appears in labelled masks")
require(label_stems.issubset(score_stems),
        "A labelled channel has no test score file")
passed("Label coverage", "81 labelled channels; T-10 scored but unlabelled")

# 5. Evaluation result tables.
channel_csv = DL / "deep_learning_channel_metrics.csv"
overall_csv = DL / "deep_learning_overall_metrics.csv"
require(channel_csv.is_file() and overall_csv.is_file(),
        "Evaluation metrics CSV files are missing")

channel_metrics = pd.read_csv(channel_csv)
overall_metrics = pd.read_csv(overall_csv)
require(len(channel_metrics) == 162,
        f"Expected 162 channel/model rows, found {len(channel_metrics)}")
require(len(overall_metrics) == 2,
        f"Expected 2 overall model rows, found {len(overall_metrics)}")

for frame_name, frame in (
    ("channel metrics", channel_metrics),
    ("overall metrics", overall_metrics),
):
    numeric = frame.select_dtypes(include=[np.number])
    require(not numeric.empty, f"No numeric columns in {frame_name}")
    require(np.isfinite(numeric.to_numpy(dtype=float)).all(),
            f"Non-finite numeric values in {frame_name}")

require(set(overall_metrics["model"]) ==
        {"LSTM Predictor", "LSTM Autoencoder"},
        f"Unexpected model names: {overall_metrics['model'].tolist()}")
passed("Evaluation metrics",
       f"{len(channel_metrics)} channel rows; {len(overall_metrics)} overall model rows")

print("\n========== PHASE 5 FINAL AUDIT ==========")
for name, ok, detail in checks:
    print(f"{'PASS' if ok else 'FAIL'} | {name} | {detail}")
print(f"\nChecks passed: {len(checks)}")
print("PHASE 5 ARTIFACT INTEGRITY AUDIT PASSED.")