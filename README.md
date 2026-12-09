# Model Engineering & Evaluation Lab — BANKING77 Intent Classification

[![CI](https://github.com/ritvij9/Model_Engineering_Evaluation_Lab/actions/workflows/ci.yml/badge.svg)](https://github.com/ritvij9/Model_Engineering_Evaluation_Lab/actions/workflows/ci.yml)

A reproducible comparison of classical TF-IDF features and pretrained sentence
embeddings for routing banking customer messages to one of 77 intents
([BANKING77](https://huggingface.co/datasets/PolyAI/banking77)). It also packages the
winning model behind an inference API that returns the intent, a confidence score,
the top-k intents and a configurable escalate-to-human flag.

The project has two versions. **V2** (current) fixes the methodology issues found in
an audit of **V1**. V1's results are kept unchanged as a historical record.

## Results (V2)

Every model family received **identical tuning**: the same 5-fold stratified
cross-validation on the official training set, the same C grid (0.1–300) and the same
selection metric (mean macro-F1). The official test set was not used for any
decision.

| Model | Selected C | CV macro-F1 (mean ± sd) | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| minilm | 30 | 92.18 ± 0.27 | 93.05% | 93.03% |
| tfidf_word_char | 10 | 89.67 ± 0.25 | 91.30% | 91.32% |
| tfidf_word | 10 | 87.57 ± 0.43 | 88.99% | 89.02% |

- **Champion (chosen by CV): MiniLM embeddings + logistic regression (C=30).** It beat
  word+char TF-IDF on 5 of 5 folds (mean +2.51 pp macro-F1), and it stayed the champion
  when the CV was repeated with two other fold seeds.
- On the test set the gap is **+1.71 pp macro-F1 (95% CI [0.81, 2.67]; McNemar
  p = 2.1 × 10⁻⁴)**, much smaller than V1's +2.98 pp. Most of V1's gap came from leaving
  TF-IDF untuned.
- MiniLM is also the best calibrated (test ECE 2.9% vs 8.5% for word+char TF-IDF), but
  about 4× slower per message (p50 5.6 ms vs 1.4 ms on 4 vCPUs) and much larger
  (87 MB vs 12 MB; about 1 GB vs 0.18 GB RAM).
- With escalation tuned on training data for 97% accuracy on auto-routed messages,
  MiniLM auto-routes 89.4% of test messages at 96.99% accuracy and escalates the rest.

> **Test-set disclosure.** The official test set was already examined in V1. V2 uses
> it only as a **secondary historical benchmark**, not as an untouched independent
> evaluation. The primary evidence is the cross-validation on the training set. See
> [`docs/methodology.md`](docs/methodology.md) §7.

Full generated results, including CIs, calibration, coverage curves, error analysis,
latency and seed robustness: **[`reports/v2/RESULTS.md`](reports/v2/RESULTS.md)**.

### Historical V1 results (preserved)

| Model (V1) | Test accuracy | Test macro-F1 | How C was chosen |
|---|---:|---:|---|
| Word + character TF-IDF + LR | 89.97% | 89.96% | Not tuned (default C=1) |
| MiniLM + LR | 92.95% | 92.94% | C=10, best of {0.01, 0.1, 1, 10} on one 80/20 holdout |

The audit verified that these numbers match V1's saved predictions and reproduce on a
re-run: exactly for TF-IDF, and within one of 3,080 predictions for MiniLM. See the
note at the top of [`docs/final_results.md`](docs/final_results.md).

## Quick start

Requires **Python 3.12 or newer** (3.13 was used for the results) and about 3 GB of
free RAM for the full pipeline. The first MiniLM run downloads the model (~90 MB)
from `huggingface.co`.

**Linux / macOS (bash or zsh)**

```bash
python3 -m venv .venv
source .venv/bin/activate
# Linux only, optional: CPU-only PyTorch avoids several GB of CUDA libraries
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt
pip install -e . --no-deps
```

**Windows (PowerShell)**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt
pip install -e . --no-deps
```

Then, on any platform:

```bash
banking77 download        # fetch BANKING77 into data/raw/ and verify SHA-256 pins
banking77 validate-data   # schema, labels, checksums, duplicate/overlap report
banking77 all             # tune -> train -> evaluate -> analyze -> benchmark -> report
```

`banking77 all` takes about 5–6 minutes on 4 vCPUs. Individual stages:

| Command | What it does | Writes |
|---|---|---|
| `banking77 tune` | 5-fold CV over the shared C grid for every family (training set only) | `reports/v2/cv/` |
| `banking77 train` | Refit the selected configurations on the full training set; choose escalation thresholds | `models/v2/<family>/`, `reports/v2/models.json` |
| `banking77 evaluate` | Score the bundles on the official test set (secondary benchmark) | `reports/v2/test/` |
| `banking77 analyze` | Error analysis, calibration, coverage, V1 correction | `reports/v2/analysis/` |
| `banking77 benchmark` | Latency, memory and size, one fresh process per model | `reports/v2/benchmark/` |
| `banking77 seed-sensitivity --seeds 1,2` | Repeat the selection with other fold seeds | `reports/v2/robustness/` |
| `banking77 report` | Regenerate `reports/v2/RESULTS.md` from the files above | `reports/v2/RESULTS.md` |

Commands work from any directory: paths are resolved relative to
`configs/v2.toml`. Use `--config` or `BANKING77_CONFIG` to choose another config file,
and `--reports-dir` / `--models-dir` to write a re-run somewhere else.

## Inference

```python
from banking77 import IntentClassifier

clf = IntentClassifier.load("models/v2/minilm")  # checks the bundle's SHA-256 manifest
result = clf.predict_one("I still haven't received my new card")
print(result.intent, round(result.confidence, 3), result.escalate)
print(result.top_k)  # (("card_arrival", 0.9...), ...) — labels exactly as in BANKING77
print(result.to_dict())  # JSON-ready

clf.predict(["msg 1", "msg 2"], top_k=5, threshold=0.8)  # per-call overrides
IntentClassifier.load("models/v2/minilm", threshold=0.9)  # per-classifier override
```

```bash
banking77 predict "Why was I charged a fee for my transfer?" --top-k 3
banking77 predict --file messages.txt --model models/v2/tfidf_word_char --threshold 0.8
```

- `confidence` is the highest class probability. `escalate` is `confidence < threshold`.
- The default threshold is stored in each bundle. It was chosen on out-of-fold
  *training* predictions to reach the configured auto-routed accuracy
  (`inference.escalation_target_accuracy = 0.97`, a business assumption).
- Empty or non-string inputs raise errors. Bundles fail to load if any file's checksum
  has changed.
- Bundles contain pickles: **only load bundles you trust.** The manifest detects
  corruption or tampering after creation; it does not make an untrusted bundle safe.

## Project structure

```
configs/v2.toml            experiment configuration (data pins, shared C grid, CV, thresholds)
src/banking77/             installable package
  data.py                  download, SHA-256 checks, schema/label validation, overlap report
  splits.py                stratified folds + fingerprint
  models.py, embeddings.py feature/classifier factory; frozen MiniLM featurizer with safe cache
  tuning.py                equal-treatment CV, selection rule, paired fold differences
  stages.py                tune / train / evaluate / analyze / seed-sensitivity
  artifacts.py             model bundles with integrity manifest
  inference.py             IntentClassifier / IntentPrediction
  evaluation.py            metrics, calibration, coverage, bootstrap, McNemar
  benchmark.py             latency and memory benchmark
  report.py                generates reports/v2/RESULTS.md
  cli.py                   `banking77` command
tests/                     pytest suite (offline; synthetic data + fake encoder)
reports/v2/                V2 results (generated)
reports/*.csv|json         V1 results (historical, unchanged)
scripts/                   V1 experiment scripts (historical, unchanged)
docs/                      methodology, model card, data card, V1 documents
models/, data/raw/, .cache/  generated or downloaded locally; not committed
```

## Reproducibility

- Exact pins in `pyproject.toml`, the full environment in `requirements-lock.txt`, the
  MiniLM model pinned to commit `1110a243…`, the dataset pinned by SHA-256, and CV folds
  fingerprinted.
- **Verified on the same machine:** an independent second run of the whole pipeline,
  with a fresh embedding cache, another working directory and separate outputs,
  reproduced all CV scores, out-of-fold probabilities, test predictions and thresholds
  bit for bit.
- Across machines, TF-IDF results should match exactly. MiniLM can differ by a few
  near-tie predictions because of floating-point differences between CPUs and library
  builds.

## Testing and CI

```bash
# pytest, pytest-cov and ruff are already in requirements-lock.txt
pytest                               # full suite; tests needing data or models skip if absent
pytest -m "not slow and not data"    # what CI runs on every push
ruff check . && ruff format --check .
```

The suite covers:

- config validation, including the fairness invariant;
- data validation and checksums;
- split integrity and determinism;
- metric correctness against scikit-learn;
- CV reproducibility and the selection rule;
- the prediction contract, top-k, escalation, input validation and exact labels;
- bundle save/load, with tamper, missing-file and schema checks;
- an end-to-end pipeline run that **fails if the test set is loaded during tuning or
  training**;
- the CLI;
- consistency of the committed V1 and V2 results, and of this README's table, with the
  per-example prediction files.

GitHub Actions (`.github/workflows/ci.yml`) runs ruff and the tests on Linux (Python
3.12, 3.13) and Windows (3.13), plus a job that downloads the dataset and checks its
pins.

## Documentation

- [`docs/methodology.md`](docs/methodology.md): V2 protocol, test-set disclosure,
  statistics, and what is measured vs assumed
- [`docs/model_card.md`](docs/model_card.md): intended use, evaluation, risks and
  limitations
- [`docs/data_card.md`](docs/data_card.md): dataset provenance, pins, statistics and
  overlap checks
- [`reports/v2/RESULTS.md`](reports/v2/RESULTS.md): generated results
- [`CHANGELOG.md`](CHANGELOG.md): V1 → V2 changes
- V1 historical: [`docs/experiment_plan.md`](docs/experiment_plan.md),
  [`docs/final_results.md`](docs/final_results.md)

## Limitations

This is an offline benchmark, not a deployed routing system.

- BANKING77 has no out-of-scope class, so the model always picks one of the 77 intents.
- The test set was examined in V1.
- The 97% escalation target is an assumption, and the threshold has not been validated
  on production traffic. MiniLM missed it on the test set by 0.01 pp.
- Latency was measured on one machine.
- Not evaluated: drift monitoring, fairness across user groups, and the business cost of
  specific confusions.

See [`docs/methodology.md`](docs/methodology.md) §12–13.

## Dataset attribution

BANKING77 was introduced by PolyAI: Casanueva, I., Temčinas, T., Gerz, D., Henderson,
M., and Vulić, I. (2020). *Efficient Intent Detection with Dual Sentence Encoders*.
https://arxiv.org/abs/2003.04807. The dataset is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and is not redistributed in
this repository. See [`data/README.md`](data/README.md).

## License

The code in this repository is released under the [MIT License](LICENSE),
Copyright (c) 2026 Ritvij Tripathi.

The MIT License covers the code and documentation written for this project only. The
BANKING77 dataset keeps its own CC BY 4.0 license and attribution requirements (see
[Dataset attribution](#dataset-attribution)), and the `all-MiniLM-L6-v2` encoder is
distributed under the terms on its Hugging Face model card.
