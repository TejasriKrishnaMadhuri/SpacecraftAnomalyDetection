from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT / "data/raw/train"
TEST_DIR = ROOT / "data/raw/test"
LABEL_DIR = ROOT / "data/processed/labels"
DL_DIR = ROOT / "data/processed/deep_learning"
MODEL_DIR = ROOT / "models/deep_learning"
SCORE_DIR = DL_DIR / "test_scores"

WINDOW = 64
BATCH_SIZE = 128
THRESHOLD_QUANTILE = 0.995

SCORE_DIR.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)


class LSTMPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 16, batch_first=True)
        self.output = nn.Linear(16, 1)

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.output(sequence)


class LSTMAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.LSTM(1, 16, batch_first=True)
        self.decoder = nn.LSTM(16, 16, batch_first=True)
        self.output = nn.Linear(16, 1)

    def forward(self, x):
        encoded, _ = self.encoder(x)
        decoded, _ = self.decoder(encoded)
        return self.output(decoded)


def load_model(filename, model_class):
    checkpoint = torch.load(MODEL_DIR / filename, map_location="cpu")
    model = model_class()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def score_series(values, model, mode):
    values = np.asarray(values, dtype=np.float32)

    if len(values) < WINDOW:
        raise RuntimeError(
            f"Series too short for scoring: {len(values)} rows"
        )

    windows = np.lib.stride_tricks.sliding_window_view(
        values, WINDOW
    )

    sums = np.zeros(len(values), dtype=np.float64)
    counts = np.zeros(len(values), dtype=np.int32)

    if mode == "predict":
        offsets = np.arange(1, WINDOW)
    else:
        offsets = np.arange(WINDOW)

    with torch.inference_mode():
        for start in range(0, len(windows), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(windows))

            batch_np = np.asarray(
                windows[start:end], dtype=np.float32
            ).copy()

            batch = torch.from_numpy(batch_np).unsqueeze(-1)

            if mode == "predict":
                inputs = batch[:, :-1, :]
                targets = batch[:, 1:, :]
            else:
                inputs = batch
                targets = batch

            predictions = model(inputs)
            errors = (
                (predictions - targets).squeeze(-1).square().numpy()
            )

            starts = np.arange(start, end)[:, None]
            indices = starts + offsets[None, :]

            np.add.at(sums, indices.ravel(), errors.ravel())
            np.add.at(counts, indices.ravel(), 1)

    scores = np.full(len(values), np.nan, dtype=np.float64)
    covered = counts > 0
    scores[covered] = sums[covered] / counts[covered]

    if not np.isfinite(scores[covered]).all():
        raise RuntimeError("Non-finite anomaly scores produced.")

    return scores


def confusion_counts(actual, predicted):
    actual = np.asarray(actual, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)

    tp = int(np.sum(actual & predicted))
    fp = int(np.sum(~actual & predicted))
    fn = int(np.sum(actual & ~predicted))
    tn = int(np.sum(~actual & ~predicted))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


print("Loading trained checkpoints...")
predictor = load_model("lstm_predictor.pt", LSTMPredictor)
autoencoder = load_model("lstm_autoencoder.pt", LSTMAutoencoder)

metadata = pd.read_csv(
    DL_DIR / "normalization_metadata.csv"
)

if metadata["channel"].nunique() != 82:
    raise RuntimeError("Expected 82 unique normalization records.")

channel_metrics = []
overall_counts = {
    "LSTM Predictor": [],
    "LSTM Autoencoder": [],
}

labelled_channels = 0
unlabelled_channels = 0

print("\nScoring validation and test telemetry...")
print("Threshold calibration: validation scores only")
print("Threshold quantile:", THRESHOLD_QUANTILE)

for row in metadata.itertuples(index=False):
    channel = row.channel

    train_path = TRAIN_DIR / f"{channel}.npy"
    test_path = TEST_DIR / f"{channel}.npy"

    train = np.load(train_path, mmap_mode="r")
    test = np.load(test_path, mmap_mode="r")

    center = float(row.center)
    scale = float(row.scale)
    split_row = int(row.split_row)

    if scale <= 0 or not np.isfinite(scale):
        raise RuntimeError(f"Invalid normalization scale: {channel}")

    train_values = np.asarray(train[:, 0], dtype=np.float64)
    test_values = np.asarray(test[:, 0], dtype=np.float64)

    # All normalization parameters come from training telemetry.
    normalized_train = (
        (train_values - center) / scale
    ).astype(np.float32)

    normalized_test = (
        (test_values - center) / scale
    ).astype(np.float32)

    validation_values = normalized_train[split_row:]

    if len(validation_values) < WINDOW:
        raise RuntimeError(
            f"Insufficient validation rows: {channel}"
        )

    if len(normalized_test) < WINDOW:
        raise RuntimeError(
            f"Insufficient test rows: {channel}"
        )

    # Validation scores establish thresholds independently
    # for each channel and each detector.
    val_predictor = score_series(
        validation_values, predictor, "predict"
    )
    val_autoencoder = score_series(
        validation_values, autoencoder, "reconstruct"
    )

    predictor_threshold = float(
        np.quantile(
            val_predictor[np.isfinite(val_predictor)],
            THRESHOLD_QUANTILE,
        )
    )

    autoencoder_threshold = float(
        np.quantile(
            val_autoencoder[np.isfinite(val_autoencoder)],
            THRESHOLD_QUANTILE,
        )
    )

    # Test labels are not used during scoring or calibration.
    test_predictor = score_series(
        normalized_test, predictor, "predict"
    )
    test_autoencoder = score_series(
        normalized_test, autoencoder, "reconstruct"
    )

    np.savez_compressed(
        SCORE_DIR / f"{channel}.npz",
        predictor_score=test_predictor,
        autoencoder_score=test_autoencoder,
        predictor_threshold=np.float64(predictor_threshold),
        autoencoder_threshold=np.float64(autoencoder_threshold),
    )

    label_path = LABEL_DIR / f"{channel}.npz"

    if not label_path.exists():
        unlabelled_channels += 1
        print(f"{channel}: scored; no labelled evaluation mask")
        continue

    with np.load(label_path) as labels:
        actual = labels["is_anomaly"].astype(bool)

    if len(actual) != len(normalized_test):
        raise RuntimeError(
            f"Test/label length mismatch for {channel}: "
            f"{len(normalized_test)} vs {len(actual)}"
        )

    labelled_channels += 1

    detector_scores = {
        "LSTM Predictor": (
            test_predictor, predictor_threshold
        ),
        "LSTM Autoencoder": (
            test_autoencoder, autoencoder_threshold
        ),
    }

    for detector, (scores, threshold) in detector_scores.items():
        covered = np.isfinite(scores)

        if not covered.any():
            raise RuntimeError(
                f"No scored test points for {channel}/{detector}"
            )

        predicted = scores[covered] >= threshold
        result = confusion_counts(actual[covered], predicted)

        channel_metrics.append({
            "channel": channel,
            "model": detector,
            "threshold_quantile": THRESHOLD_QUANTILE,
            "threshold": threshold,
            "evaluated_points": int(covered.sum()),
            **result,
        })

        overall_counts[detector].append(result)

    print(
        f"{channel}: test rows={len(test_values)}, "
        f"labelled points={len(actual)}, scored"
    )

if labelled_channels != 81:
    raise RuntimeError(
        f"Expected 81 labelled channels, got {labelled_channels}"
    )

if unlabelled_channels != 1:
    raise RuntimeError(
        f"Expected one unlabelled channel, got {unlabelled_channels}"
    )

channel_df = pd.DataFrame(channel_metrics)
channel_path = DL_DIR / "deep_learning_channel_metrics.csv"
channel_df.to_csv(channel_path, index=False)

overall_rows = []

for detector, results in overall_counts.items():
    tp = sum(item["tp"] for item in results)
    fp = sum(item["fp"] for item in results)
    fn = sum(item["fn"] for item in results)
    tn = sum(item["tn"] for item in results)

    micro_precision = tp / (tp + fp) if tp + fp else 0.0
    micro_recall = tp / (tp + fn) if tp + fn else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall /
        (micro_precision + micro_recall)
        if micro_precision + micro_recall else 0.0
    )

    detector_rows = channel_df[
        channel_df["model"] == detector
    ]

    overall_rows.append({
        "model": detector,
        "labelled_channels": len(results),
        "evaluated_points": tp + fp + fn + tn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "macro_precision": detector_rows["precision"].mean(),
        "macro_recall": detector_rows["recall"].mean(),
        "macro_f1": detector_rows["f1"].mean(),
        "threshold_quantile": THRESHOLD_QUANTILE,
    })

overall_df = pd.DataFrame(overall_rows)
overall_path = DL_DIR / "deep_learning_overall_metrics.csv"
overall_df.to_csv(overall_path, index=False)

print("\n========== DEEP LEARNING TEST RESULTS ==========")
print(overall_df.to_string(index=False))

print("\n========== OUTPUT VERIFICATION ==========")
print("Labelled channels evaluated:", labelled_channels)
print("Unlabelled channels scored:", unlabelled_channels)
print("Per-channel metrics:", channel_path)
print("Overall metrics:", overall_path)
print("Per-channel score files:", len(list(SCORE_DIR.glob("*.npz"))))

assert len(channel_df) == 162
assert len(list(SCORE_DIR.glob("*.npz"))) == 82
assert np.isfinite(
    overall_df[
        ["micro_precision", "micro_recall", "micro_f1", "macro_f1"]
    ].to_numpy()
).all()

print("\nDEEP LEARNING TEST EVALUATION PASSED.")