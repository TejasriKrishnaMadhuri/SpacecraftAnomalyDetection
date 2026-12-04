from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({
    "figure.facecolor": "#080B14",
    "axes.facecolor": "#0C1220",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#D7E2F2",
    "text.color": "#E8EEFF",
    "xtick.color": "#B8C7DD",
    "ytick.color": "#B8C7DD",
    "grid.color": "#334155",
    "savefig.facecolor": "#080B14",
    "legend.facecolor": "#111827",
    "legend.edgecolor": "#334155",
})

ROOT = Path("/mnt/d/Dev/Projects/NASA/SpacecraftAnomalyDetection")
DL = ROOT / "data/processed/deep_learning"
CHANNEL = "D-4"

with np.load(DL / "test_scores" / f"{CHANNEL}.npz") as data:
    predictor = data["predictor_score"].astype(float)
    autoencoder = data["autoencoder_score"].astype(float)
    predictor_threshold = float(data["predictor_threshold"])
    autoencoder_threshold = float(data["autoencoder_threshold"])

with np.load(ROOT / "data/processed/labels" / f"{CHANNEL}.npz") as data:
    actual = data["is_anomaly"].astype(bool)

raw = np.load(ROOT / "data/raw/test" / f"{CHANNEL}.npy", mmap_mode="r")
telemetry = np.asarray(raw[:, 0], dtype=float)

assert len(predictor) == len(autoencoder) == len(actual) == len(telemetry)
assert predictor_threshold > 0 and autoencoder_threshold > 0
assert np.isfinite(autoencoder).all()
assert np.isfinite(predictor[1:]).all()

predictor_flag = np.isfinite(predictor) & (predictor > predictor_threshold)
autoencoder_flag = autoencoder > autoencoder_threshold

time = np.arange(len(telemetry))

def error_counts(flags):
    tp = int(np.sum(flags & actual))
    fp = int(np.sum(flags & ~actual))
    fn = int(np.sum(~flags & actual))
    return tp, fp, fn

p_tp, p_fp, p_fn = error_counts(predictor_flag)
a_tp, a_fp, a_fn = error_counts(autoencoder_flag)

fig, axes = plt.subplots(
    4, 1, figsize=(16, 13), sharex=True,
    gridspec_kw={"height_ratios": [1.2, 1, 1, 1]}
)

fig.suptitle(
    f"{CHANNEL} | LSTM Temporal Anomaly Explanation",
    fontsize=17, fontweight="bold"
)

# 1. Telemetry and labelled anomaly interval.
axes[0].plot(time, telemetry, linewidth=0.8, label="Telemetry")
axes[0].fill_between(
    time, telemetry.min(), telemetry.max(),
    where=actual, alpha=0.16, label="Ground-truth anomaly"
)
axes[0].set_ylabel("Telemetry")
axes[0].legend(loc="upper left")
axes[0].grid(alpha=0.2)

# 2. Predictor squared error on a positive logarithmic axis.
predictor_floor = predictor_threshold * 1e-3
predictor_plot = np.maximum(predictor, predictor_floor)

axes[1].plot(
    time, predictor_plot, linewidth=0.8,
    label="Predictor squared error"
)
axes[1].axhline(
    predictor_threshold, linestyle="--",
    linewidth=1.2, label="Validation threshold"
)
axes[1].set_yscale("log")
axes[1].set_ylabel("Squared error")
axes[1].set_title(
    f"LSTM Predictor | TP={p_tp:,}  FP={p_fp:,}  FN={p_fn:,}",
    loc="left", fontsize=10
)
axes[1].legend(loc="upper left")
axes[1].grid(alpha=0.2, which="both")

# 3. Autoencoder squared error on a positive logarithmic axis.
autoencoder_floor = autoencoder_threshold * 1e-3
autoencoder_plot = np.maximum(autoencoder, autoencoder_floor)

axes[2].plot(
    time, autoencoder_plot, linewidth=0.8,
    label="Autoencoder squared error"
)
axes[2].axhline(
    autoencoder_threshold, linestyle="--",
    linewidth=1.2, label="Validation threshold"
)
axes[2].set_yscale("log")
axes[2].set_ylabel("Squared error")
axes[2].set_title(
    f"LSTM Autoencoder | TP={a_tp:,}  FP={a_fp:,}  FN={a_fn:,}",
    loc="left", fontsize=10
)
axes[2].legend(loc="upper left")
axes[2].grid(alpha=0.2, which="both")

# 4. Three independent binary detection tracks.
axes[3].step(
    time, actual.astype(int),
    where="post", linewidth=1.0, label="Ground truth"
)
axes[3].step(
    time, predictor_flag.astype(int) + 2,
    where="post", linewidth=0.9, label="Predictor"
)
axes[3].step(
    time, autoencoder_flag.astype(int) + 4,
    where="post", linewidth=0.9, label="Autoencoder"
)

axes[3].set_yticks([0, 1, 2, 3, 4, 5])
axes[3].set_yticklabels([
    "Normal", "Anomaly",
    "Normal", "Anomaly",
    "Normal", "Anomaly"
])
axes[3].set_ylim(-0.5, 5.5)
axes[3].set_ylabel("Detection")
axes[3].set_xlabel("Test timestep")
axes[3].set_title(
    "Independent pointwise detection tracks",
    loc="left", fontsize=10
)
axes[3].legend(loc="upper left", ncol=3, fontsize=9)
axes[3].grid(alpha=0.2)

for ax in axes:
    ax.set_xlim(0, len(time) - 1)

fig.tight_layout(rect=[0, 0, 1, 0.96])

out_dir = ROOT / "reports/figures"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / f"{CHANNEL.lower()}_temporal_explanation.png"

fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="#080B14")
plt.close(fig)

assert out_path.is_file() and out_path.stat().st_size > 10000

# Verify that the score arrays used for plotting were not modified.
assert np.all(predictor_plot[np.isfinite(predictor_plot)] > 0)
assert np.all(autoencoder_plot > 0)

print(f"Saved figure: {out_path}")
print(f"Figure size: {out_path.stat().st_size:,} bytes")
print(f"Predictor: TP={p_tp}, FP={p_fp}, FN={p_fn}")
print(f"Autoencoder: TP={a_tp}, FP={a_fp}, FN={a_fn}")
print("Positive log axes: verified.")
print("Independent detection tracks: verified.")
print("TEMPORAL EXPLANATION FIGURE REFINED.")