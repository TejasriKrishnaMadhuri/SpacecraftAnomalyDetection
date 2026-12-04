# Spacecraft Anomaly Detection

An experimental machine-learning framework for detecting anomalies in NASA SMAP and MSL spacecraft telemetry.

## Research Overview

This project evaluates classical and deep-learning approaches to spacecraft telemetry anomaly detection using the benchmark described by Hundman et al. (2018).

## Dataset

- 82 training arrays and 82 test arrays.
- 81 unique labelled channels.
- T-10 is scored but remains unlabelled and is excluded from labelled metrics.
- 105 anomaly sequences: 62 point and 43 contextual.
- 63,738 unique labelled anomaly timesteps.

## Methods

Classical baselines: Robust Z-Score, Local Median, and Isolation Forest.

Deep-learning models: LSTM Predictor and LSTM Autoencoder.

Deep-learning configuration: window length 64, stride 16, threshold quantile 0.995.

## Overall Micro-F1 Results

| Model | Micro F1 |
|---|---:|
| Robust Z-Score | 0.339502 |
| Local Median | 0.081634 |
| Isolation Forest | 0.083944 |
| LSTM Predictor | 0.441516 |
| LSTM Autoencoder | 0.390943 |

The LSTM Predictor achieved the highest overall micro-F1 among these evaluated models. Performance varies by channel.

## Interactive Dashboard

The Streamlit application contains six sections:

1. Mission overview
2. NASA mission context
3. Model comparison
4. Channel intelligence
5. Temporal investigation
6. Research artifacts

## Run the Application

Activate the project Python environment with the required dependencies, then run from the project root:

```bash
python -m streamlit run app/streamlit_app.py --server.port 8502
```

Open http://localhost:8502 in your browser.

Install the pinned dependencies from `requirements.txt` before running the application.

## Project Structure

## Public Project Structure

- `app/`: Streamlit dashboard
- `docs/`: research documentation
- `licenses/`: retained third-party licence material
- `models/`: trained model artifacts
- `reports/`: evaluation outputs and figures
- `src/`: data processing, models, and evaluation
- `requirements.txt`: pinned Python dependencies
- `LICENSE` and `THIRD_PARTY_NOTICES.md`: licensing information

Raw, interim, and processed datasets are excluded from the public repository. They must be acquired separately; consult `docs/DATA_PROVENANCE.md` and `docs/PREPROCESSING_POLICY.md`. Unverified NASA-themed image assets are also excluded.

## Research Documentation

- [Data provenance](docs/DATA_PROVENANCE.md)
- [Preprocessing policy](docs/PREPROCESSING_POLICY.md)
- [NASA mission context](docs/NASA_MISSION_CONTEXT.md)
- [Phase 4: Baseline evaluation](docs/PHASE4_MODEL_EVALUATION.md)
- [Phase 5: Deep learning](docs/PHASE5_DEEP_LEARNING.md)
- [Phase 6: Explainability](docs/PHASE6_EXPLAINABILITY.md)
- [Research references](docs/REFERENCES.md)

## Limitations

This is an experimental research project using a historical benchmark. It is not a live spacecraft monitoring system and is not certified for operational use.

## Reference

Hundman et al. (2018). Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding. ACM SIGKDD.

https://arxiv.org/abs/1802.04431
