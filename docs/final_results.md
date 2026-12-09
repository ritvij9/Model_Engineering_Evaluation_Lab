# Model Engineering & Evaluation Lab — Final Results

> **Historical V1 results — preserved unchanged below this note.** Superseded by V2
> ([`reports/v2/RESULTS.md`](../reports/v2/RESULTS.md), [`docs/methodology.md`](methodology.md)).
>
> Audit findings about this V1 document (verified December 2026):
> - The V1 accuracy and macro-F1 figures below match the saved prediction files exactly.
>   An independent re-run reproduced the TF-IDF test result exactly. The MiniLM test result
>   reproduced to within one prediction out of 3,080 (92.92% vs. 92.95%): a near-tie that flips
>   under small floating-point differences between machines and library builds.
> - **The comparison is not like for like.** MiniLM's regularization was tuned (C=10), but the TF-IDF
>   model used the default C=1. In V2 both families get identical cross-validated tuning.
> - **The runtime table in Section 5 comes from a different run** than
>   `reports/official_test_summary.json`, which records 9.13 s / 4.60 s / 31.35 s / 0.189 s /
>   0.0024 s.
> - The MiniLM error analysis (`reports/minilm_errors.csv`) used the C=1 model, not the selected
>   C=10 model. The corrected analysis is in `reports/v2/analysis/v1_correction/`.


## 1. Objective

Classify banking customer-support messages into 77 intents using the BANKING77 dataset. The intended application is automated message routing.

## 2. Dataset

- Dataset: BANKING77
- Training examples: 10,003
- Official test examples: 3,080
- Number of intent classes: 77
- Language: English
- Source: https://huggingface.co/datasets/PolyAI/banking77
- Original paper: https://arxiv.org/abs/2003.04807
- Dataset license: CC BY 4.0; preserve attribution and comply with the license terms.

The official test set was reserved for final evaluation. Model selection and regularization tuning were performed using a validation split of the official training data.

## 3. Experiments

### Experiment A — Word TF-IDF baseline

A Logistic Regression classifier using word-level TF-IDF features with unigrams and bigrams.

Validation macro-F1: 0.8416.

### Experiment B — Word and character TF-IDF

Extended the baseline with character n-grams to capture additional spelling and wording patterns.

Validation macro-F1: 0.8908.

### Experiment C — MiniLM sentence embeddings

Encoded messages with `sentence-transformers/all-MiniLM-L6-v2` and trained a Logistic Regression classifier on the resulting 384-dimensional embeddings.

With the initial regularization setting C=1:

- Validation accuracy: 0.9045
- Validation macro-F1: 0.9073

### Experiment D — Regularization tuning

Compared Logistic Regression C values of 0.01, 0.1, 1, and 10 using validation macro-F1.

The selected value was C=10, with validation macro-F1 of 0.9224. The official test set was not used to choose this value.

## 4. Official Test Results

| Model | Accuracy | Macro-F1 | Test examples |
|---|---:|---:|---:|
| Word + character TF-IDF | 0.8997 | 0.8996 | 3,080 |
| MiniLM embeddings + Logistic Regression (C=10) | 0.9295 | 0.9294 | 3,080 |

MiniLM improved accuracy by approximately 2.99 percentage points and macro-F1 by approximately 2.98 percentage points compared with the word-plus-character TF-IDF model.

On the official test set, MiniLM made 217 errors, compared with 309 for the TF-IDF model.

## 5. Runtime Observations

Measured on the development machine:

| Operation | Word + character TF-IDF | MiniLM pipeline |
|---|---:|---:|
| Model fitting / classifier fitting | 8.03 s | 4.01 s |
| Embedding generation | Not applicable | 21.97 s |
| Test prediction / classifier prediction | 0.163 s | 0.0024 s |

These timings measure different pipeline stages and should not be interpreted as a direct end-to-end latency comparison. MiniLM embedding generation is a material cost and must be included when measuring end-to-end inference for previously unseen messages.

Timings are machine- and environment-dependent.

## 6. Error Analysis

The validation error analysis identified recurring confusion between semantically related intents, including:

- `direct_debit_payment_not_recognised` and `card_payment_not_recognised`
- `pending_transfer` and `balance_not_updated_after_bank_transfer`
- `top_up_failed` and other top-up or card-payment intents
- `transfer_not_received_by_recipient` and `transfer_timing`

These errors suggest that some messages share vocabulary or describe closely related customer problems. Further investigation should examine the actual examples and class-level metrics before proposing changes.

The validation analysis also showed that performance varied by intent. Aggregate scores alone therefore do not establish that every intent is handled reliably.

## 7. Limitations

- The dataset represents a defined set of English banking queries and may not represent every bank, customer population, or production distribution.
- Some intents are semantically similar, making routing errors possible.
- Accuracy and macro-F1 do not measure the business cost of individual misclassifications.
- No production traffic, human review workflow, or live routing system was evaluated.
- The recorded timings are local measurements, not production service-level guarantees.
- Confidence calibration, out-of-scope detection, drift monitoring, and human escalation have not been validated as production capabilities.

## 8. Conclusion

MiniLM sentence embeddings with Logistic Regression (C=10) achieved the strongest measured performance in these experiments, reaching 92.95% accuracy and 92.94% macro-F1 on the official BANKING77 test set.

The word-plus-character TF-IDF model remains a useful classical baseline. It achieved 89.97% accuracy and 89.96% macro-F1 on the same test set.

The results support choosing MiniLM for further investigation, but do not by themselves establish production readiness. A deployment decision should also consider end-to-end latency, resource requirements, confidence-based escalation, class-specific failure costs, and monitoring.

## 9. Reproducibility Artifacts

The `reports/` directory contains the saved metrics, classification reports, predictions, comparisons, and official test summary.

Key files:

- `reports/official_test_summary.json`
- `reports/official_test_comparison.csv`
- `reports/word_char_tfidf_test_classification_report.csv`
- `reports/minilm_embeddings_logreg_C10_test_classification_report.csv`
- `reports/word_char_tfidf_test_predictions.csv`
- `reports/minilm_embeddings_logreg_C10_test_predictions.csv`

Recorded package versions and experiment settings should be retained alongside the scripts when publishing the project.
