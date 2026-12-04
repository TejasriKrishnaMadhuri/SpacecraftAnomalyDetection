from pathlib import Path
import numpy as np
import pandas as pd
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

data = pd.read_csv(DL / "deep_learning_channel_metrics.csv")

required = {"channel", "model", "f1"}
assert required.issubset(data.columns), "Required metric columns are missing."

wide = data.pivot(index="channel", columns="model", values="f1")

predictor_name = "LSTM Predictor"
autoencoder_name = "LSTM Autoencoder"

assert predictor_name in wide.columns
assert autoencoder_name in wide.columns
assert len(wide) == 81
assert wide[[predictor_name, autoencoder_name]].notna().all().all()

wide = wide.sort_values(
    by=[predictor_name, autoencoder_name],
    ascending=False
)

predictor = wide[predictor_name].to_numpy()
autoencoder = wide[autoencoder_name].to_numpy()
channels = wide.index.to_list()

fig, axes = plt.subplots(
    1, 2, figsize=(16, 13),
    gridspec_kw={"width_ratios": [1.0, 1.35]}
)

fig.suptitle(
    "Cross-Channel LSTM Anomaly Detection Performance",
    fontsize=16, fontweight="bold"
)

# Panel 1: per-channel F1 heatmap.
matrix = np.column_stack([predictor, autoencoder])

im = axes[0].imshow(
    matrix, aspect="auto", interpolation="nearest",
    vmin=0, vmax=1
)

axes[0].set_title("Per-channel F1 comparison")
axes[0].set_xticks([0, 1])
axes[0].set_xticklabels(["Predictor", "Autoencoder"])
axes[0].set_yticks(np.arange(len(channels)))
axes[0].set_yticklabels(channels, fontsize=6)
axes[0].set_ylabel("Telemetry channel")

colorbar = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
colorbar.set_label("F1 score")

# Panel 2: paired channel-level F1 comparison.
axes[1].scatter(
    predictor, autoencoder,
    alpha=0.75, s=28, label="Telemetry channels"
)
axes[1].plot(
    [0, 1], [0, 1], linestyle="--",
    linewidth=1, label="Equal F1"
)

axes[1].set_xlim(-0.03, 1.03)
axes[1].set_ylim(-0.03, 1.03)
axes[1].set_aspect("equal", adjustable="box")
axes[1].set_xlabel("LSTM Predictor F1")
axes[1].set_ylabel("LSTM Autoencoder F1")
axes[1].set_title("Which model performs better per channel?")
axes[1].legend(loc="lower right")
axes[1].grid(alpha=0.25)

predictor_wins = int(np.sum(predictor > autoencoder))
autoencoder_wins = int(np.sum(autoencoder > predictor))
ties = int(np.sum(np.isclose(predictor, autoencoder)))

fig.text(
    0.69, 0.035,
    f"Predictor wins: {predictor_wins} | "
    f"Autoencoder wins: {autoencoder_wins} | Ties: {ties}",
    ha="center", fontsize=10
)

fig.tight_layout(rect=[0, 0.055, 1, 0.95])

out_dir = ROOT / "reports/figures"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "cross_channel_model_f1.png"

fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="#080B14")
plt.close(fig)

assert out_path.is_file() and out_path.stat().st_size > 10000

print("========== CROSS-CHANNEL FIGURE ==========")
print(f"Channels: {len(channels)}")
print(f"Predictor wins: {predictor_wins}")
print(f"Autoencoder wins: {autoencoder_wins}")
print(f"Ties: {ties}")
print(f"Saved: {out_path}")
print(f"Size: {out_path.stat().st_size:,} bytes")
print("CROSS-CHANNEL FIGURE GENERATED.")