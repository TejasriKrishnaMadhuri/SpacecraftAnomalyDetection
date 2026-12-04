# Data Provenance

## 1. Project Dataset

This project uses the NASA SMAP/MSL spacecraft telemetry anomaly
detection benchmark associated with the research of Hundman et al. (2018).

Primary research:
https://arxiv.org/abs/1802.04431

Original research implementation and dataset repository:
https://github.com/khundman/telemanom

Dataset mirror used for source verification and acquisition:
https://huggingface.co/datasets/appleparan/telemanom

## 2. Dataset Acquisition

The original NumPy telemetry files were downloaded from the
repository's original data directory structure.

Local storage:

- Training data: `data/raw/train/`
- Test data: `data/raw/test/`

Acquired files:

| Item | Count |
|---|---:|
| Training NumPy files | 82 |
| Test NumPy files | 82 |
| Total NumPy files | 164 |
| Total channel IDs represented | 82 |

All 164 original NumPy files were downloaded or previously verified.
Each file was checked against its repository-provided expected size
and LFS SHA-256 checksum.

Verification outcome:

- Newly downloaded files: 163
- Previously verified files: 1
- Failed file verifications: 0

The source repository revision identifier has not yet been recorded.
It will be added when independently verified.

## 3. Channel and Array Structure

The dataset contains two spacecraft groups:

| Spacecraft | Unique labelled channels | Array width |
|---|---:|---:|
| SMAP | 54 | 25 columns |
| MSL | 27 | 55 columns |
| Total labelled channels | 81 | Varies |

There is one additional downloaded channel, T-10, without a corresponding
record in the supplied anomaly-label CSV.

Observed array structure:

- Every inspected array has a numeric `float64` data type.
- Each array contains a telemetry column and additional binary-valued
  columns.
- SMAP arrays contain 25 columns.
- MSL arrays contain 55 columns.
- Training and test feature widths agree for every channel.

The exact semantic interpretation of every feature will be documented
after verification against the original research implementation.

## 4. Label Data and Anomaly Annotations

The label file is `labeled_anomalies.csv`.

It contains 82 records representing 81 unique channel IDs.
P-2 occurs twice and both source records are preserved.

Verified label statistics:

| Item | Count |
|---|---:|
| Label records | 82 |
| Unique labelled channels | 81 |
| Point anomaly sequences | 62 |
| Contextual anomaly sequences | 43 |
| Total anomaly sequences | 105 |

Spacecraft breakdown:

| Spacecraft | Point | Contextual |
|---|---:|---:|
| SMAP | 43 | 26 |
| MSL | 19 | 17 |
| Total | 62 | 43 |

The source annotations use zero-based indices with inclusive end
indices. Interval length is calculated as:

`end_index - start_index + 1`

### P-2 annotation

P-2 has two source records:

- [5350, 6575]
- [5300, 6420]

These intervals overlap. Both original annotations must be retained
in provenance records. A combined binary timestep-level ground-truth
mask must not count an overlapping timestep more than once.

### T-10 annotation coverage

T-10 has a downloaded training and test file but no corresponding
record in the supplied label CSV. It must not be treated as a labelled
normal channel. Its use in supervised evaluation requires a separate,
explicit decision.

## 5. Data Integrity and Statistical Checks

All 164 NumPy arrays were successfully opened using NumPy with
memory-mapped loading.

Validation results:

- All arrays loaded successfully.
- All arrays contain numeric values.
- All arrays are non-empty.
- All inspected values are finite.
- All 82 channel IDs have matching training and test files.
- Training and test feature widths agree.
- Label `num_values` agrees with the corresponding test-array length.
- All 105 labelled anomaly intervals fit within their test arrays.

### Constant training telemetry

Sixteen channels have zero standard deviation in their training
telemetry column. Two additional channels have very low training
telemetry variation.

These channels require special consideration during model training.
They are not silently removed or treated as ordinary variable
training series.

### Values outside [-1, 1]

A total of 5,557 test telemetry values lie outside the range [-1, 1].

The largest observed test telemetry value is approximately 258.1081
in M-6, at zero-based test index 1863. This index lies within the
labelled M-6 anomaly interval [1850, 2030].

Consequently, values outside [-1, 1] must not be automatically clipped
or discarded without a scientifically justified transformation.

## 6. Label CSV Integrity

The downloaded label CSV was independently compared between the
Hugging Face dataset mirror and the original Telemanom repository.

Both copies were byte-identical.

- File size: 3,956 bytes
- SHA-256:
  `057CE2D6C8875982BF4E5404AEFEA14EFDCBCE413D80826D2B737C95B59B7539`

## 7. Licensing and Attribution

The repository's `LICENSE.txt` contains a BSD 3-Clause-style licence
and identifies:

Copyright (c) 2018, California Institute of Technology (Caltech).
U.S. Government sponsorship acknowledged.

A reviewed copy of the upstream licence material is included in the public release at:

`licenses/TELEMANOM_LICENSE.txt`

The original repository-review copy remains locally under
`data/interim/repository_review/` and is excluded from the public release.
The dataset attribution and applicable licence terms must be preserved
when redistributing covered material. The licensing discrepancy described
in `THIRD_PARTY_NOTICES.md` remains subject to independent verification.

The original implementation's README also contains licensing
information. Dataset and source-code licensing should be assessed
separately rather than assuming that one licence automatically governs
every component.

## 8. Research and Preprocessing Policy

The following principles will guide subsequent experiments:

1. Preserve the original downloaded NumPy files.
2. Keep source anomaly annotations intact.
3. Do not silently remove channels with constant training telemetry.
4. Do not automatically clip telemetry values to [-1, 1].
5. Record every transformation applied during preprocessing.
6. Separate training data from test data during model fitting.
7. Avoid using labelled test anomalies to fit normal-data preprocessing
   transformations.
8. Report channel-level limitations and evaluation assumptions.
9. Maintain reproducible dataset and experiment records.

## 9. Verification Status

Dataset acquisition and initial structural validation: COMPLETE.

Label metadata and anomaly interval validation: COMPLETE.

Preprocessing policy and validation: COMPLETE.

Baseline and deep-learning model experiments and evaluation: COMPLETE.

Model explainability analysis and research documentation: COMPLETE.

Detailed semantic interpretation of every telemetry feature and
complete mapping of benchmark channels to physical spacecraft
subsystems remain limitations.

Last updated: 2026-12-04

## 10. Annotation Index Convention — Source Verified

The anomaly annotation indices are zero-based, and both the start and
end indices are inclusive.

This convention was verified against the original Telemanom sources:

1. The original dataset maintainer confirmed that annotation indices
   begin at zero and that the final valid index is `num_values - 1`.
   https://github.com/khundman/telemanom/issues/8

2. The original evaluation implementation constructs labelled
   intervals using `range(start_index, end_index + 1)`, confirming
   that the end index is included.
   https://github.com/khundman/telemanom/blob/master/telemanom/detector.py

This convention will be used when constructing timestep-level
ground-truth anomaly masks.
