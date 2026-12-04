# Third-Party Notices

This document describes the intended licensing boundaries for this research project. It is not legal advice or a guarantee of complete rights clearance.

## 1. Original project code

Original code authored for this project is intended to be released under the MIT License in the root `LICENSE` file.

The root `LICENSE` identifies the copyright holder as `MADDALA TEJASRI KRISHNA MADHURI`.

The MIT License applies only to original project material for which the copyright holder has the right to grant that licence. It does not automatically cover datasets, third-party source code, images, dependencies, or other third-party materials.

## 2. SMAP/MSL telemetry benchmark

This project uses the SMAP/MSL spacecraft telemetry anomaly benchmark associated with:

Hundman, K. et al. (2018), "Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding", Proceedings of KDD 2018.
https://arxiv.org/abs/1802.04431

Dataset provenance and preprocessing are documented in `docs/DATA_PROVENANCE.md` and `docs/PREPROCESSING_POLICY.md`.

The reviewed Telemanom source materials include `licenses/TELEMANOM_LICENSE.txt`. Its README refers to Apache 2.0, while the supplied licence file contains BSD-style terms. The Hugging Face dataset card also identifies BSD-3-Clause metadata.

These references are not proof that every upstream component has identical licensing terms. Users should independently inspect the original source materials before redistribution.

## 3. NASA mission information and imagery

NASA and JPL mission pages are cited as factual references. Their inclusion does not imply NASA or JPL endorsement.

Unverified NASA-themed image assets are excluded from the intended public release through `.gitignore` entries for:

- `assets/nasa_missions/`
- `app/static/`

The application has fallback behaviour when these images are unavailable. Do not add these assets to a public release until their sources, creators, applicable licences, and redistribution permissions have been verified.

Do not use NASA names, insignia, logos, or other protected marks in a way that implies sponsorship or endorsement.

## 4. Python dependencies

Direct dependencies and pinned versions are listed in `requirements.txt`. Each dependency remains subject to its own licence and upstream notices. Those licences are separate from this project's MIT licence.

## 5. Trained model artifacts

Trained model files and generated outputs should not be assumed to inherit the MIT licence simply because this project's code produced them. Consider the training data and applicable third-party terms before redistribution.

## 6. Verification

This notice records the current attribution and licensing boundaries. It is not exhaustive legal advice. Verify unclear third-party rights with the relevant rights holder before redistribution.
