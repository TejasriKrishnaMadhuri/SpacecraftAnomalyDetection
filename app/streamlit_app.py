from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import time as _time
from io import BytesIO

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

ROOT = Path(__file__).resolve().parents[1]
DL = ROOT / "data/processed/deep_learning"
LABELS = ROOT / "data/processed/labels"
RAW_TEST = ROOT / "data/raw/test"
FIGURES = ROOT / "reports/figures"

st.set_page_config(
    page_title="Spacecraft Anomaly Intelligence",
    page_icon=":material/monitoring:",
    layout="wide"
)

page_slot = st.empty()
# SPACECRAFT_COSMIC_THEME_V1
st.markdown("""
<style>
/* Global deep-space background */
.stApp {
    background:
        linear-gradient(
            180deg,
            rgba(3, 7, 18, 0.92) 0%,
            rgba(3, 7, 18, 0.95) 55%,
            rgba(3, 7, 18, 0.97) 100%
        );
    color: #E8EEFF;
}

/* Main content */
[data-testid="stMain"] {
    background: transparent;
}

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* Header */
h1, h2, h3 {
    color: #EDF2FF !important;
    letter-spacing: -0.025em;
}

h1 {
    font-weight: 750 !important;
}

h2, h3 {
    font-weight: 650 !important;
}

p, label, .stMarkdown, .stCaption {
    color: #C5D0EA;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #070910 0%, #0A0E19 65%, #0D0B18 100%);
    border-right: 1px solid rgba(135, 155, 255, 0.17);
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] p {
    color: #E8EEFF !important;
}

/* Refined metric cards â€” minimal mission-control styling */
[data-testid="stMetric"] {
    background: rgba(17, 24, 42, 0.48);
    border: 1px solid rgba(133, 155, 255, 0.10);
    border-radius: 10px;
    padding: 14px 16px;
    box-shadow: none;
}

[data-testid="stMetricLabel"] {
    color: #AAB9DE !important;
}

[data-testid="stMetricValue"] {
    color: #F1F4FF !important;
}

/* Research panels and expanders */
div[data-testid="stExpander"] {
    background: rgba(17, 24, 42, 0.88);
    border: 1px solid rgba(56, 189, 248, 0.18);
    border-radius: 12px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: rgba(125, 150, 235, 0.23);
    border-radius: 14px;
    background: rgba(10, 14, 25, 0.78);
}

/* Buttons */
.stButton > button {
    border: 1px solid rgba(151, 139, 255, 0.48);
    border-radius: 9px;
    background: linear-gradient(110deg, #28245C, #35266F);
    color: #F4F2FF;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    border-color: #A99AFF;
    background: linear-gradient(110deg, #373078, #49358D);
    color: #FFFFFF;
}

/* Input controls */
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-baseweb="textarea"] {
    background-color: #111827;
    border-color: rgba(56, 189, 248, 0.24);
    color: #E8EEFF;
    border-radius: 9px;
}

/* Tables */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border: 1px solid rgba(125, 150, 235, 0.2);
    border-radius: 10px;
    overflow: hidden;
}

/* Dividers and captions */
hr {
    border-color: rgba(135, 155, 255, 0.19);
}

[data-testid="stCaptionContainer"] {
    color: #91A2C8;
}

/* Images */
[data-testid="stImage"] img {
    border-radius: 10px;
}

/* Links */
a {
    color: #AFA5FF !important;
}

a:hover {
    color: #D2CBFF !important;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 11px;
}

/* Dark Streamlit header and Deploy toolbar */
[data-testid="stHeader"] {
    background: rgba(5, 8, 23, 0.96) !important;
}
[data-testid="stToolbar"] {
    background: transparent !important;
}
[data-testid="stDecoration"] {
    background: transparent !important;
}
[data-testid="stAppDeployButton"] button {
    background: #171B31 !important;
    color: #E8EEFF !important;
    border: 1px solid rgba(151, 139, 255, 0.48) !important;
}
[data-testid="stHeader"] button,
[data-testid="stToolbar"] button {
    color: #E8EEFF !important;
}
[data-testid="stHeader"] button svg,
[data-testid="stToolbar"] button svg {
    fill: #E8EEFF !important;
    color: #E8EEFF !important;
}

/* Readable research notices */
.research-note,
.research-disclaimer {
    padding: 15px 19px;
    margin: 14px 0 20px 0;
    border-radius: 12px;
    color: #E8EEFF !important;
    font-size: 0.94rem;
    line-height: 1.65;
    background: rgba(10, 18, 39, 0.96);
}
.research-note {
    border: 1px solid rgba(56, 189, 248, 0.48);
}
.research-disclaimer {
    border: 1px solid rgba(245, 180, 75, 0.55);
    background: rgba(35, 27, 18, 0.96);
}
.research-note p,
.research-disclaimer p {
    color: #E8EEFF !important;
    margin: 0;
}
/* Final UI corrections */
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"] {
    background: transparent !important;
}
[data-testid="stAppDeployButton"] button {
    background: rgba(12, 18, 35, 0.48) !important;
    color: #E8EEFF !important;
    border: 1px solid rgba(151, 139, 255, 0.38) !important;
    box-shadow: none !important;
}
/* Permanent white Streamlit sidebar arrows */
[data-testid="stSidebar"] [data-testid="stIconMaterial"],
[data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"] {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
    filter: none !important;
}

[data-testid="stSidebar"] button[aria-label="Collapse sidebar"],
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebar"] button[aria-label="Collapse sidebar"]:hover,
[data-testid="stExpandSidebarButton"]:hover,
[data-testid="stSidebar"] button[aria-label="Collapse sidebar"]:focus,
[data-testid="stExpandSidebarButton"]:focus {
    color: #FFFFFF !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    opacity: 1 !important;
}[data-testid="stDataFrame"],
[data-testid="stTable"],
[data-testid="stDataFrame"] > div,
[data-testid="stTable"] > div {
    background: rgba(8, 13, 27, 0.96) !important;
    color: #E8EEFF !important;
    border-color: rgba(125, 150, 235, 0.32) !important;
}
[data-testid="stDataFrame"] canvas {
    background-color: #0B1220 !important;
}
[data-baseweb="popover"],
[data-baseweb="menu"],
[data-baseweb="select"] ul,
[role="listbox"],
[role="option"] {
    background: #101A2D !important;
    color: #E8EEFF !important;
}
[role="option"]:hover,
[aria-selected="true"] {
    background: #28365A !important;
    color: #FFFFFF !important;
}
[data-baseweb="select"] *,
[data-baseweb="input"] *,
[data-baseweb="textarea"] {
    color: #E8EEFF !important;
}
[data-testid="stPlotlyChart"],
[data-testid="stImage"],
[data-testid="stPyplot"] {
    background: transparent !important;
}
[data-testid="stPyplot"] img {
    background: #080B14 !important;
}
[data-testid="stDataFrame"] *,
[data-testid="stTable"] *,
[data-testid="stMarkdownContainer"] table {
    color: #DCE6FA;
}
[data-testid="stMarkdownContainer"] table {
    background: rgba(8, 13, 27, 0.96);
}
[data-testid="stMarkdownContainer"] th {
    background: #17243B;
    color: #F1F4FF !important;
}
[data-testid="stMarkdownContainer"] td {
    background: rgba(12, 20, 36, 0.94);
}
.stCaption, [data-testid="stCaptionContainer"] {
    color: #B6C5E2 !important;
    font-size: 0.88rem !important;
}
.research-note, .research-disclaimer {
    display: block;
    visibility: visible;
    opacity: 1;
}

/* Dark-theme dropdowns */
[data-testid="stSelectbox"] label {
    color: #C5D2F0 !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background-color: rgba(10, 15, 30, 0.94) !important;
    border-color: rgba(125, 150, 235, 0.35) !important;
    color: #F1F4FF !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] span {
    color: #F1F4FF !important;
}
[data-baseweb="popover"] [role="listbox"] {
    background-color: #101729 !important;
}
[data-baseweb="popover"] [role="option"] {
    color: #E8EEFF !important;
}
[data-baseweb="popover"] [role="option"]:hover {
    background-color: #253451 !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"]:focus-within {
    border-color: #69B9F5 !important;
    box-shadow: 0 0 0 1px #69B9F5 !important;
}
</style>
""", unsafe_allow_html=True)



CHANNEL_METRICS = DL / "deep_learning_channel_metrics.csv"
OVERALL_METRICS = DL / "deep_learning_overall_metrics.csv"

# Public dashboard copies are used only when local research data is absent.
if not CHANNEL_METRICS.exists():
    CHANNEL_METRICS = ROOT / "reports/dashboard_data/deep_learning_channel_metrics.csv"

if not OVERALL_METRICS.exists():
    OVERALL_METRICS = ROOT / "reports/dashboard_data/deep_learning_overall_metrics.csv"

required = [CHANNEL_METRICS, OVERALL_METRICS]
missing = [str(path) for path in required if not path.is_file()]

if missing:
    st.error("Dashboard evaluation metrics are unavailable.")
    st.write(missing)
    st.stop()

@st.cache_data(show_spinner=False)
def load_metrics(channel_path, overall_path, channel_mtime, overall_mtime):
    channel_data = pd.read_csv(channel_path)
    overall_data = pd.read_csv(overall_path)
    return channel_data, overall_data


channels, overall = load_metrics(
    str(CHANNEL_METRICS),
    str(OVERALL_METRICS),
    CHANNEL_METRICS.stat().st_mtime,
    OVERALL_METRICS.stat().st_mtime,
)

@st.cache_data(show_spinner=False, max_entries=8)
def load_image_bytes(image_path, image_mtime_ns, image_size):
    """Cache static dashboard images to avoid repeated disk reads."""
    return Path(image_path).read_bytes()


@st.cache_data(show_spinner=False, max_entries=12)
def build_model_comparison_chart_png(metric, metric_label, model_names, metric_values):
    """Cache the display-only model comparison chart."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    model_colors = ["#38BDF8", "#A78BFA"]
    bars = ax.bar(
        model_names, metric_values,
        color=model_colors[:len(model_names)],
        edgecolor="#DCE6FA", linewidth=0.8, width=0.55, zorder=3
    )

    for bar in bars:
        value = bar.get_height()
        ax.annotate(
            f"{value:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 8), textcoords="offset points",
            ha="center", va="bottom",
            color="#F1F5FF", fontsize=10, fontweight="bold"
        )

    ax.set_ylabel(metric_label, labelpad=10)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_title(f"Model comparison: {metric_label}", pad=16, fontweight="bold")
    ax.tick_params(axis="x", rotation=0, pad=9)
    ax.tick_params(axis="y", labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=100)
    png_bytes = buffer.getvalue()
    plt.close(fig)
    return png_bytes


@st.cache_data(show_spinner=False)
def load_available_temporal_channels(
    score_dir, label_dir, raw_dir,
    score_dir_mtime, label_dir_mtime, raw_dir_mtime
):
    score_files = sorted(Path(score_dir).glob("*.npz"))
    return [
        path.stem for path in score_files
        if (Path(label_dir) / f"{path.stem}.npz").exists()
        and (Path(raw_dir) / f"{path.stem}.npy").exists()
    ]


@st.cache_data(show_spinner=False, max_entries=1)
def load_temporal_channel(channel, score_mtime, label_mtime, raw_mtime):
    with np.load(DL / "test_scores" / f"{channel}.npz") as scores:
        predictor_score = scores["predictor_score"].astype(float)
        autoencoder_score = scores["autoencoder_score"].astype(float)
        predictor_threshold = float(scores["predictor_threshold"])
        autoencoder_threshold = float(scores["autoencoder_threshold"])

    with np.load(LABELS / f"{channel}.npz") as masks:
        actual = masks["is_anomaly"].astype(bool)

    raw = np.load(RAW_TEST / f"{channel}.npy", mmap_mode="r")
    telemetry = np.asarray(raw[:, 0], dtype=float)

    return (
        predictor_score, autoencoder_score,
        predictor_threshold, autoencoder_threshold,
        actual, telemetry
    )


@st.cache_data(show_spinner=False, max_entries=8)
def build_temporal_chart_png(
    channel, score_mtime, label_mtime, raw_mtime,
    telemetry, predictor_score, autoencoder_score, actual,
    predictor_threshold, autoencoder_threshold
):
    """Build and cache the display-only temporal chart as PNG bytes."""
    _downsample_t0 = _time.perf_counter()

    max_plot_points = 3000
    plot_step = max(1, int(np.ceil(len(telemetry) / max_plot_points)))
    bin_starts = np.arange(0, len(telemetry), plot_step)
    bin_counts = np.diff(np.append(bin_starts, len(telemetry)))
    time = bin_starts + (bin_counts - 1) / 2

    telemetry_display = np.add.reduceat(telemetry, bin_starts) / bin_counts
    telemetry_min = np.minimum.reduceat(telemetry, bin_starts)
    telemetry_max = np.maximum.reduceat(telemetry, bin_starts)
    predictor_display = np.maximum.reduceat(predictor_score, bin_starts)
    autoencoder_display = np.maximum.reduceat(autoencoder_score, bin_starts)
    actual_display = np.logical_or.reduceat(actual, bin_starts)

    downsample_ms = (_time.perf_counter() - _downsample_t0) * 1000
    _plot_t0 = _time.perf_counter()

    fig, axes = plt.subplots(3, 1, figsize=(11, 7), dpi=80, sharex=True)

    axes[0].fill_between(
        time, telemetry_min, telemetry_max,
        alpha=0.20, linewidth=0,
        label="Within-bin minâ€“max range"
    )
    axes[0].plot(
        time, telemetry_display,
        linewidth=0.7, label="Bin mean"
    )
    axes[0].fill_between(
        time, telemetry_display.min(), telemetry_display.max(),
        where=actual_display, alpha=0.18
    )
    axes[0].set_ylabel("Telemetry")
    axes[0].set_title("Telemetry and labelled anomalies")
    axes[0].grid(alpha=0.2)

    axes[1].plot(
        time,
        np.maximum(predictor_display, predictor_threshold * 1e-3),
        label="Predictor"
    )
    axes[1].axhline(
        predictor_threshold, linestyle="--", label="Predictor threshold"
    )
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Squared error")
    axes[1].legend()
    axes[1].grid(alpha=0.2, which="both")

    axes[2].plot(
        time,
        np.maximum(autoencoder_display, autoencoder_threshold * 1e-3),
        label="Autoencoder"
    )
    axes[2].axhline(
        autoencoder_threshold, linestyle="--", label="Autoencoder threshold"
    )
    axes[2].set_yscale("log")
    axes[2].set_ylabel("Squared error")
    axes[2].set_xlabel("Test timestep")
    axes[2].legend()
    axes[2].grid(alpha=0.2, which="both")

    plot_ms = (_time.perf_counter() - _plot_t0) * 1000
    _layout_t0 = _time.perf_counter()
    fig.tight_layout()
    layout_ms = (_time.perf_counter() - _layout_t0) * 1000

    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=80)
    png_bytes = buffer.getvalue()
    plt.close(fig)

    return png_bytes, downsample_ms, plot_ms, layout_ms


predictor_name = "LSTM Predictor"
autoencoder_name = "LSTM Autoencoder"

st.sidebar.title("Mission navigation")
page = st.sidebar.radio(
    "Select view",
    [
        "Mission overview",
        "NASA mission context",
        "Model comparison",
        "Channel intelligence",
        "Temporal investigation",
        "Research artifacts",
    ],
)

st.sidebar.divider()
st.sidebar.caption("Research prototype — not an operational flight system")

with page_slot.container():
    st.title("Spacecraft Anomaly Intelligence")
    st.caption(
        "Experimental LSTM-based telemetry anomaly detection "
        "| NASA SMAP/MSL benchmark"
    )
    if page == "Mission overview":
        st.header("Mission overview")
        st.write(
            "A research dashboard for examining telemetry anomaly detection "
            "using an LSTM Predictor and LSTM Autoencoder."
        )
    
        predictor = overall.loc[overall["model"] == predictor_name].iloc[0]
        autoencoder = overall.loc[overall["model"] == autoencoder_name].iloc[0]
    
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Labelled channels", int(predictor["labelled_channels"]))
        c2.metric("Test points", f'{int(predictor["evaluated_points"]):,}')
        c3.metric("Predictor micro F1", f'{predictor["micro_f1"]:.4f}')
        c4.metric("Autoencoder micro F1", f'{autoencoder["micro_f1"]:.4f}')
    
        st.subheader("Model evaluation summary")
        display = overall[
            [
                "model",
                "micro_precision",
                "micro_recall",
                "micro_f1",
                "macro_f1",
            ]
        ].copy()
        st.table(display, width="stretch", hide_index=True, border="horizontal")
    
        st.subheader("Explainability evidence")
        temporal_figure = FIGURES / "dashboard" / "d-4_temporal_explanation.png"
        cross_figure = FIGURES / "dashboard" / "cross_channel_model_f1.png"
    
        col1, col2 = st.columns(2)
        if temporal_figure.exists():
            col1.image(load_image_bytes(str(temporal_figure), temporal_figure.stat().st_mtime_ns, temporal_figure.stat().st_size), caption="D-4 temporal explanation")
        if cross_figure.exists():
            col2.image(load_image_bytes(str(cross_figure), cross_figure.stat().st_mtime_ns, cross_figure.stat().st_size), caption="Cross-channel F1 comparison")
    
        st.markdown("""
        <div class="research-note">
            <p><strong>Evaluation note:</strong> Metrics are pointwise test
            results. Thresholds were calibrated using validation scores at
            quantile 0.995. T-10 is scored but excluded from labelled metrics.</p>
        </div>
        """, unsafe_allow_html=True)
    
    elif page == "NASA mission context":
        smap_image = ROOT / "assets/nasa_missions/smap_satellite_dashboard.webp"
        curiosity_image = ROOT / "assets/nasa_missions/curiosity_mars_dashboard.webp"

        smap_image_bytes = None
        curiosity_image_bytes = None

        if smap_image.is_file():
            stat = smap_image.stat()
            smap_image_bytes = load_image_bytes(str(smap_image), stat.st_mtime_ns, stat.st_size)

        if curiosity_image.is_file():
            stat = curiosity_image.stat()
            curiosity_image_bytes = load_image_bytes(str(curiosity_image), stat.st_mtime_ns, stat.st_size)
    
        st.header("NASA Mission Intelligence")
        st.caption(
            "Mission reference profiles | SMAP and Mars Science Laboratory"
        )
    
        with st.container(border=True):
            st.markdown(
                "Explore the NASA missions represented in the SMAP/MSL telemetry "
                "anomaly benchmark. Mission imagery and descriptions provide "
                "scientific context; they are not additional model inputs."
            )
    
        smap_col, msl_col = st.columns(2, gap="large")
    
        with smap_col:
            with st.container(border=True):
                if smap_image_bytes is not None:
                    st.image(smap_image_bytes, use_container_width=True)
                    st.caption("Local illustrative image; source and redistribution rights are unverified.")
                else:
                    st.info("Mission image omitted from this public release pending source and licence verification.")
                st.subheader("SMAP")
                st.caption("Soil Moisture Active Passive | Earth observation")
                st.write(
                    "Launched on 31 January 2015, SMAP measures global soil "
                    "moisture and freeze/thaw conditions to improve understanding "
                    "of Earth's water and energy cycles."
                )
                st.markdown(
                    "[NASA Science](https://science.nasa.gov/mission/smap/)  |  "
                    "[NASA JPL](https://www.jpl.nasa.gov/missions/soil-moisture-active-passive-smap/)"
                )
                st.caption("Mission facts are linked to official NASA/JPL references below.")
    
        with msl_col:
            with st.container(border=True):
                if curiosity_image_bytes is not None:
                    st.image(curiosity_image_bytes, use_container_width=True)
                    st.caption("Local illustrative image; source and redistribution rights are unverified.")
                else:
                    st.info("Mission image omitted from this public release pending source and licence verification.")
                st.subheader("Mars Science Laboratory")
                st.caption("Curiosity rover | Mars exploration")
                st.write(
                    "Launched on 26 November 2011, Curiosity landed in Gale "
                    "Crater on 6 August 2012. It investigates Martian geology "
                    "and whether ancient environments could have supported life."
                )
                st.markdown(
                    "[NASA Science](https://science.nasa.gov/mission/msl-curiosity/)  |  "
                    "[NASA JPL](https://www.jpl.nasa.gov/missions/mars-science-laboratory-curiosity-rover-msl/)"
                )
                st.caption("Mission facts are linked to official NASA/JPL references below.")
    
        st.divider()
    
        st.subheader("NASA open-data resources")
        resource_cols = st.columns(3)
    
        resources = [
            ("NASA Open Data", "https://data.nasa.gov/"),
            ("NASA APIs", "https://api.nasa.gov/"),
            ("NASA Image Library", "https://images.nasa.gov/"),
        ]
    
        for column, (name, url) in zip(resource_cols, resources):
            with column:
                with st.container(border=True):
                    st.markdown(f"**{name}**")
                    st.markdown(f"[Explore resource]({url})")
    
        st.markdown(
            '<div class="research-note">'
            '<strong>NASA data integration notice</strong><br>'
            'These portals provide access to wider NASA resources. '
            'Their datasets are not automatically integrated into this project.'
            '</div>',
            unsafe_allow_html=True,
        )
    
        st.divider()
    
        st.subheader("Connection to this research")
    
        metric_cols = st.columns(3)
        metric_cols[0].metric("Telemetry channels", "82")
        metric_cols[1].metric("Labelled channels", "81")
        metric_cols[2].metric("Unlabelled channels", "1")
    
        st.write(
            "The experiments use the SMAP/MSL telemetry anomaly benchmark. "
            "T-10 is present in the data but has no labelled anomaly record. "
            "The benchmark channel identifiers do not provide a complete "
            "mapping to physical spacecraft subsystems."
        )
    
        st.markdown("""
        <div class="research-disclaimer">
            <p><strong>Research prototype only.</strong> This application does
            not receive live NASA telemetry, operate spacecraft, or represent
            an official NASA system.</p>
        </div>
        """, unsafe_allow_html=True)
    
        context_doc = ROOT / "docs/NASA_MISSION_CONTEXT.md"
        if context_doc.exists():
            with st.expander("View NASA mission reference documentation"):
                st.code(
                    context_doc.read_text(encoding="utf-8"),
                    language="markdown"
                )
    elif page == "Model comparison":
        st.header("Model comparison")
    
        display = overall[
            ["model", "micro_f1", "macro_f1"]
        ].rename(columns={
            "model": "Model",
            "micro_f1": "Micro F1",
            "macro_f1": "Macro F1",
        })
    
        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True
        )
    
        metric_options = {
            "Micro F1": "micro_f1",
            "Macro F1": "macro_f1",
            "Micro Precision": "micro_precision",
            "Micro Recall": "micro_recall",
            "Macro Precision": "macro_precision",
            "Macro Recall": "macro_recall",
        }
    
        metric_label = st.selectbox(
            "Metric",
            list(metric_options.keys())
        )
        metric = metric_options[metric_label]
    
        chart_png = build_model_comparison_chart_png(
            metric,
            metric_label,
            tuple(overall["model"].astype(str)),
            tuple(float(value) for value in overall[metric])
        )
        st.image(chart_png, use_container_width=True)
    
        st.caption(
            "Micro metrics pool evaluated timestamps; macro metrics average "
            "channel-level metrics. They answer different questions."
        )
    elif page == "Channel intelligence":
        st.header("Channel intelligence")
    
        model = st.selectbox(
            "Model",
            [predictor_name, autoencoder_name]
        )
        selected = channels[channels["model"] == model].copy()
        selected = selected.sort_values("f1", ascending=False)
    
        c1, c2, c3 = st.columns(3)
        c1.metric("Channels", len(selected))
        c2.metric("Median channel F1", f'{selected["f1"].median():.4f}')
        c3.metric("Zero-F1 channels", int((selected["f1"] == 0).sum()))
    
        st.dataframe(
            selected[
                ["channel", "precision", "recall", "f1",
                 "tp", "fp", "fn", "tn", "threshold"]
            ],
            use_container_width=True,
            hide_index=True,
            column_config={
                "channel": st.column_config.TextColumn("Channel"),
                "precision": st.column_config.NumberColumn("Precision", format="%.4f"),
                "recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                "f1": st.column_config.NumberColumn("F1 score", format="%.4f"),
                "tp": st.column_config.NumberColumn("True positives", format="%d"),
                "fp": st.column_config.NumberColumn("False positives", format="%d"),
                "fn": st.column_config.NumberColumn("False negatives", format="%d"),
                "tn": st.column_config.NumberColumn("True negatives", format="%d"),
                "threshold": st.column_config.NumberColumn("Threshold", format="%.6f"),
            }
        )
    
        st.subheader("Inspect one channel")
        channel = st.selectbox(
            "Telemetry channel",
            sorted(selected["channel"].unique())
        )
        row = selected[selected["channel"] == channel].iloc[0]
    
        a, b, c = st.columns(3)
        a.metric("Precision", f'{row["precision"]:.4f}')
        b.metric("Recall", f'{row["recall"]:.4f}')
        c.metric("F1", f'{row["f1"]:.4f}')
    
    elif page == "Temporal investigation":
        st.header("Temporal investigation")
    
        temporal_requirements = [
            DL / "test_scores",
            LABELS,
            RAW_TEST,
        ]
        unavailable = [
            str(path.relative_to(ROOT))
            for path in temporal_requirements
            if not path.exists()
        ]

        if unavailable:
            st.warning("Temporal investigation is unavailable in this public deployment.")
            st.info(
                "Per-channel score arrays, processed labels, and raw test telemetry "
                "are intentionally excluded from the public repository. "
                "The complete temporal investigation remains available in the local "
                "research environment."
            )
            st.stop()

        available = load_available_temporal_channels(
            str(DL / "test_scores"),
            str(LABELS),
            str(RAW_TEST),
            (DL / "test_scores").stat().st_mtime_ns,
            LABELS.stat().st_mtime_ns,
            RAW_TEST.stat().st_mtime_ns,
        )
    
        if not available:
            st.warning("No labelled channels are available for temporal inspection.")
            st.stop()
    
        channel = st.selectbox("Select labelled channel", available)
    
        predictor_score, autoencoder_score, predictor_threshold, autoencoder_threshold, actual, telemetry = load_temporal_channel(
            channel,
            (DL / "test_scores" / f"{channel}.npz").stat().st_mtime_ns,
            (LABELS / f"{channel}.npz").stat().st_mtime_ns,
            (RAW_TEST / f"{channel}.npy").stat().st_mtime_ns,
        )
    
        if not (
            len(telemetry) == len(actual)
            == len(predictor_score) == len(autoencoder_score)
        ):
            st.error("Array lengths do not match. Temporal plot stopped.")
            st.stop()
    
        predictor_flags = (
            np.isfinite(predictor_score)
            & (predictor_score > predictor_threshold)
        )
        autoencoder_flags = autoencoder_score > autoencoder_threshold
    
        def counts(flags):
            tp = int(np.sum(flags & actual))
            fp = int(np.sum(flags & ~actual))
            fn = int(np.sum(~flags & actual))
            precision = tp / (tp + fp) if tp + fp else 0
            recall = tp / (tp + fn) if tp + fn else 0
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall else 0
            )
            return tp, fp, fn, precision, recall, f1
    
        p = counts(predictor_flags)
        a = counts(autoencoder_flags)
    
        st.subheader(f"{channel} — Temporal Model Evidence")
        c1, c2 = st.columns(2)
        c1.metric("Predictor F1", f"{p[5]:.4f}")
        c2.metric("Autoencoder F1", f"{a[5]:.4f}")
    
        c1, c2 = st.columns(2)
        c1.write(f"Predictor: TP {p[0]:,} | FP {p[1]:,} | FN {p[2]:,}")
        c2.write(f"Autoencoder: TP {a[0]:,} | FP {a[1]:,} | FN {a[2]:,}")
    
        _score_file = DL / "test_scores" / f"{channel}.npz"
        _label_file = LABELS / f"{channel}.npz"
        _raw_file = RAW_TEST / f"{channel}.npy"
    
        _cache_lookup_t0 = _time.perf_counter()
        (
            _temporal_png,
            _build_downsample_ms,
            _build_plot_ms,
            _build_layout_ms,
        ) = build_temporal_chart_png(
            channel,
            _score_file.stat().st_mtime_ns,
            _label_file.stat().st_mtime_ns,
            _raw_file.stat().st_mtime_ns,
            telemetry,
            predictor_score,
            autoencoder_score,
            actual,
            predictor_threshold,
            autoencoder_threshold,
        )
        _cache_lookup_ms = (_time.perf_counter() - _cache_lookup_t0) * 1000
    
        _image_t0 = _time.perf_counter()
        st.image(_temporal_png, use_container_width=True)
        _image_ms = (_time.perf_counter() - _image_t0) * 1000
    
        st.caption(
            f"PNG cache lookup: {_cache_lookup_ms:.1f} ms | "
            f"Chart build on cache miss â€” downsampling: {_build_downsample_ms:.1f} ms, "
            f"plot: {_build_plot_ms:.1f} ms, layout: {_build_layout_ms:.1f} ms | "
            f"Image handling: {_image_ms:.1f} ms"
        )
    
        st.caption(
            "Thresholds are validation-derived. Ground-truth labels are used "
            "here for retrospective evaluation and visualization."
        )
    
    elif page == "Research artifacts":
        st.header("Research artifacts")
    
        artifacts = [
            ROOT / "docs/DATA_PROVENANCE.md",
            ROOT / "docs/PREPROCESSING_POLICY.md",
            ROOT / "docs/PHASE4_MODEL_EVALUATION.md",
            ROOT / "docs/PHASE5_DEEP_LEARNING.md",
            ROOT / "docs/PHASE6_EXPLAINABILITY.md",
            ROOT / "docs/NASA_MISSION_CONTEXT.md",
            ROOT / "reports/figures/d-4_temporal_explanation.png",
            ROOT / "reports/figures/cross_channel_model_f1.png",
            ROOT / "reports/explainability/d-4_temporal_explanations.csv",
        ]
    
        rows = []
        for path in artifacts:
            rows.append({
                "Artifact": str(path.relative_to(ROOT)),
                "Size (bytes)": path.stat().st_size if path.exists() else None,
            })
    
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    
        st.subheader("Research documentation")
        for path in artifacts:
            if path.suffix == ".md" and path.exists():
                with st.expander(path.name):
                    st.markdown(path.read_text(encoding="utf-8"))
    
    st.divider()
    st.caption(
        "Spacecraft Anomaly Detection | Research prototype | "
        "NASA SMAP/MSL telemetry benchmark"
    )
    
    
