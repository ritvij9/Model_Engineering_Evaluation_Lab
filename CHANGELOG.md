# Changelog

## 2.0.0 — V2 (December 2026)

Driven by a technical audit of V1. V1 code, results and documents are kept; V1 documents have a short audit note prepended.

### Methodology
- Equal hyperparameter tuning for every model family: one stratified 5-fold CV on the official training set, one shared C grid (0.1–300) and one selection metric (mean macro-F1). Per-family overrides are rejected by config validation.
- Selection, final-model choice and escalation thresholds use training data only. The test set is reported as a secondary historical benchmark, with an explicit disclosure that it was examined in V1.
- Paired bootstrap CIs, exact McNemar tests, per-fold paired differences, and a robustness repeat with extra CV seeds.
- MiniLM error analysis uses the selected configuration; V1's holdout analysis is redone with the C=10 model it should have used.

### Engineering
- Installable `banking77` package and CLI; configuration in `configs/v2.toml`, with paths independent of the working directory.
- SHA-256-pinned dataset download and validation of schema, labels, missing values and overlap; the 77 labels are preserved exactly.
- Model bundles with a SHA-256 manifest and a self-contained MiniLM encoder pinned to a Hugging Face commit.
- `IntentClassifier`: intent, confidence, top-k and a configurable escalation flag.
- Calibration (ECE/MCE/NLL/Brier), coverage-vs-threshold analysis, per-process latency and memory benchmark.
- `reports/v2/RESULTS.md` is generated from the artifacts, and tests check that the README quotes them correctly.
- Exact dependency pins, `requirements-lock.txt`, ruff, pytest suite, GitHub Actions (Linux and Windows).
- MIT License for the project code (`LICENSE`); the dataset keeps its separate CC BY 4.0 license.

### Results
- Champion: MiniLM + LR (C=30), CV macro-F1 92.18 ± 0.27; test 93.05% accuracy / 93.03% macro-F1.
- Tuned word+char TF-IDF (C=10): CV 89.67 ± 0.25; test 91.30% / 91.32% (V1, untuned: 89.97% / 89.96%).
- Test gap MiniLM − TF-IDF: +1.71 pp macro-F1 [0.81, 2.67] (V1 reported +2.98 pp).

## 1.0.0 — V1 (October 2026)
- Word TF-IDF, word+char TF-IDF and MiniLM + logistic regression on BANKING77; C tuned for MiniLM on one 80/20 holdout; official test evaluation of two models; validation error analysis.
