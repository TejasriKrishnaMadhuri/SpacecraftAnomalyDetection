# Telemetry Preprocessing Policy

## 1. Purpose

This document records the preprocessing decisions for the
NASA SMAP/MSL spacecraft telemetry anomaly detection project.

The objective is to preserve the original observations while
developing reproducible and leakage-aware model inputs.

## 2. Original Data Preservation

- Original NumPy arrays are immutable source data.
- Raw arrays are stored under data/raw/.
- Preprocessing must write derived outputs separately.
- Original observations must not be clipped or overwritten.
- NumPy arrays are loaded with allow_pickle=False.

## 3. Feature Structure

Each channel contains:

- Column 0: continuous telemetry measurement.
- Columns 1 onward: additional binary-valued features. Their complete semantic interpretation has not yet been verified against the original research implementation.

The audit found 5,616 binary-valued features across train and test
arrays. These are referred to as command features in this document
for consistency with the dataset terminology; their complete physical
or operational semantics have not been independently verified.

These binary-valued features will remain identifiable and will not
be scaled as continuous telemetry measurements.

## 4. Training and Test Distribution Findings

The audit examined 82 train and 82 test channel arrays.

Training telemetry categories:

- 16 channels with exactly constant training telemetry.
- An earlier audit identified 2 very-low-variation channels using
  its original exploratory criteria.
- A later scaling experiment identified 8 very-low-variation
  channels using the explicit training standard-deviation threshold
  of 0.01. These are separate exploratory classifications.

All 82 test channels have non-constant telemetry.

The constant and low-variance training channels require
special handling during scaling and model development.

## 5. Extreme Values

The test telemetry audit identified 5,557 values outside
the interval [-1, 1].

Of these:

- 1,486 occurred inside labelled anomaly intervals.
- 4,071 occurred outside labelled anomaly intervals.

The overall extreme-value enrichment ratio was 2.5531.

This is a descriptive association, not proof of causation
or a complete anomaly detection rule.

Extreme observations will be preserved. No automatic
clipping will be applied based solely on their magnitude.

## 6. Scaling Policy

- Any fitted transformation must use training data only.
- Test observations must never influence fitted parameters.
- Continuous telemetry and the binary-valued auxiliary features
  must be handled separately.
- Constant training channels must not be assigned an
  artificial standard deviation.
- Very-low-variance channels must be investigated before
  applying variance-based scaling.
- Raw and scaled model-input variants may be compared
  experimentally.
- The selected transformation must be documented.

## 7. Label and Evaluation Leakage

The benchmark anomaly annotations describe test intervals.

These labels are reserved for evaluation and analysis.
They must not be used to fit scalers, imputers, feature
transformations, or unsupervised training models.

Unlabelled channels or unannotated time steps must not
automatically be assumed to represent normal behaviour.

## 8. Known Special Cases

- M-6 has constant training telemetry at -1.0 and a test
  maximum of approximately 258.108 at index 1863.
- The M-6 maximum lies inside its annotated point-anomaly
  interval.
- A-1 and R-1 have constant training telemetry at 0.999.
- A-5 and P-14 have very low training variation.

These observations must be retained and investigated,
not silently removed.

## 9. Reproducibility

Derived datasets and analysis outputs must be stored
separately from raw source data.

Every preprocessing experiment should record:

- Input data and channel.
- Transformation method.
- Fitted training parameters.
- Output location.
- Validation results.

## 10. Current Status

Exploratory data analysis and label validation are complete
for the checks documented above.

Final preprocessing transformations and model-specific
feature decisions remain subject to experimental validation.

## Scaling Experiment - 2026-11-29
### Experiment scope

A comparative scaling experiment was performed on the telemetry feature
(column 0) across all 82 training and test channel pairs.

The following transformations were evaluated:

- StandardScaler
- RobustScaler

For every channel, scaler parameters were fitted exclusively on its
training telemetry. The fitted transformation was then applied to both
training and test telemetry. Test data was not used to fit the scalers.

Original NumPy files were not modified.

### Training-channel variability

Using training telemetry standard deviation as an exploratory
classification measure:

- Variable channels: 58
- Constant channels: 16
- Very-low-variation channels (standard deviation below 0.01): 8

The eight very-low-variation channels were:

A-5, P-14, D-5, P-10, E-6, D-3, G-4 and D-4.

The threshold of 0.01 is an exploratory analysis threshold. It is not
a decision to remove these channels or a final preprocessing rule.

### Scaling comparison

A transformed test value with absolute magnitude greater than 10 was
counted as an extreme transformed value for this experiment.

| Measurement | StandardScaler | RobustScaler |
|---|---:|---:|
| Channels with at least one test value above absolute 10 | 19 | 21 |
| Largest absolute transformed test value | 26871.576 | 30995.500 |

Among the eight very-low-variation channels:

- RobustScaler produced a lower maximum absolute transformed test
  value in seven channels.
- StandardScaler produced a lower maximum in one channel.
- No channel had equal maxima.

These results do not establish a universally superior scaler.
The comparison is descriptive and does not measure anomaly-detection
performance.

### Special case: E-6

E-6 has only two unique training telemetry values and a training IQR
of zero.

RobustScaler therefore uses its documented fallback scale of 1
instead of dividing by a zero IQR. This explains why its maximum
absolute transformed test value is approximately 1.99, compared
with approximately 596.47 for StandardScaler.

This difference must not be interpreted as proof that RobustScaler
preserves anomaly information better.

### Special case: M-6

M-6 has constant training telemetry at -1.0 and a test maximum of
approximately 258.108.

Both scalers produce a maximum transformed test value of approximately
259.108 because the constant training feature receives a fallback
scale of 1.

The extreme test value occurs within a source-annotated anomaly
interval. It must not be clipped or discarded automatically.

### Preprocessing decision

No single scaler is selected as the final transformation at this stage.

The following policy applies:

1. Preserve all original raw telemetry.
2. Fit all learned transformations using training data only.
3. Apply fitted transformations to test data without refitting.
4. Do not automatically remove constant or low-variation channels.
5. Do not automatically clip extreme telemetry values.
6. Keep binary-valued auxiliary features identifiable and do not
   apply continuous-feature scaling to them without a separate justification.
7. Compare raw, StandardScaler and RobustScaler representations
   during model development and validation.
8. Select the final preprocessing strategy using model performance,
   anomaly-detection behaviour and validation evidence.

Unannotated test timesteps are not guaranteed to be normal. Source
anomaly annotations must not be used to fit transformations.

### Experiment artifacts

The following reproducible outputs were generated:

- `data/interim/scaling_method_comparison.csv`
- `data/interim/scaling_low_variation_raw_audit.csv`

Analysis scripts:

- `src/data/compare_scaling_methods.py`
- `src/data/inspect_scaling_outliers.py`

### Status

The scaling comparison and raw distribution audit passed their
script validations on 2026-11-29.

The final preprocessing transformation remains subject to
model-based evaluation.
