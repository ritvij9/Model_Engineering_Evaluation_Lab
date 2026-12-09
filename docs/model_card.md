# Model Card — BANKING77 Intent Classifier (V2)

All figures are copied from generated files under `reports/v2/` (see
[`RESULTS.md`](../reports/v2/RESULTS.md)). The README and RESULTS headline tables are
checked against those files by tests. Other numbers were copied by hand and should be
re-checked against `RESULTS.md` after any re-run.

## Model details

| | |
|---|---|
| Name / version | `banking77-intent` 2.0.0, family `minilm` (champion selected by cross-validation) |
| Architecture | Frozen `sentence-transformers/all-MiniLM-L6-v2` encoder (pinned commit `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, 384-d normalized embeddings) followed by multinomial logistic regression, C=30 |
| Alternatives shipped | `tfidf_word_char` (word 1–2-gram + char_wb 3–5-gram TF-IDF, LR C=10), `tfidf_word` (word 1–2-gram TF-IDF, LR C=10) |
| Output | One of 77 BANKING77 intents, its probability (`confidence`), the top-k intents with probabilities, and an `escalate` flag |
| Training data | Official BANKING77 training set (10,003 messages), SHA-256 `b06e26ac…` |
| Artifact | `models/v2/minilm/`: `model.joblib`, `metadata.json`, `encoder/`, `MANIFEST.json` (SHA-256 verified on load). About 87 MB |
| License of this code | MIT (see [`LICENSE`](../LICENSE)). Dataset: CC BY 4.0, not covered by the MIT license. Encoder: see its Hugging Face model card |

## Intended use

- **Primary:** suggesting a routing intent for English retail-banking customer messages
  in a system where low-confidence messages go to a human (`escalate=True`).
- **Users:** engineers integrating the classifier behind a support-routing workflow.
- **Also suitable for:** an offline benchmark, and a teaching or reference example of
  fair model comparison.

## Out of scope

- Fully automated decisions with financial or account consequences without human review.
- Messages outside the 77 intents. The model has **no out-of-scope class** and always
  returns one of the 77 labels; low confidence is the only signal.
- Non-English text, multi-turn conversations, very long messages, or other banking
  products and markets without re-validation.

## How to use

```python
from banking77 import IntentClassifier

clf = IntentClassifier.load("models/v2/minilm")  # verifies the SHA-256 manifest
p = clf.predict_one("I still haven't received my new card")
p.intent, p.confidence, p.top_k, p.escalate  # threshold stored in the bundle
clf.predict(["...", "..."], top_k=5, threshold=0.8)  # per-call overrides
```

Labels are returned exactly as in the dataset, including `Refund_not_showing_up` and
`reverted_card_payment?`.

## Evaluation

### Model selection: 5-fold stratified CV on the training set (primary evidence)

| Family | Selected C | CV macro-F1 (mean ± sd) | CV accuracy | OOF NLL | OOF ECE |
|---|---:|---:|---:|---:|---:|
| **minilm** | 30 | **92.18 ± 0.27** | 92.14 | 0.289 | 3.13% |
| tfidf_word_char | 10 | 89.67 ± 0.25 | 89.73 | 0.448 | 9.68% |
| tfidf_word | 10 | 87.57 ± 0.43 | 87.77 | 0.624 | 17.35% |

Every family had identical tuning: the same folds, the same C grid (0.1–300) and the
same metric. MiniLM beat word+char TF-IDF on 5 of 5 folds by a mean of 2.51 pp of
macro-F1, and was the champion again when the CV was repeated with two other fold seeds
(mean across three seeds: 92.23 vs 89.90).

### Official test set: 3,080 messages, secondary historical benchmark

> The test set was already examined in V1 and is not an untouched evaluation. It was
> not used for any V2 decision. See [`methodology.md`](methodology.md) §7.

| Model | Accuracy [95% CI] | Macro-F1 [95% CI] | Errors | NLL | ECE | Top-3 accuracy |
|---|---|---|---:|---:|---:|---:|
| **minilm (C=30)** | 93.05% [92.18, 93.90] | 93.03% [92.07, 93.83] | 214 | 0.265 | 2.87% | 98.41% |
| tfidf_word_char (C=10) | 91.30% [90.29, 92.31] | 91.32% [90.25, 92.22] | 268 | 0.379 | 8.50% | 97.53% |
| tfidf_word (C=10) | 88.99% [87.92, 90.10] | 89.02% [87.83, 89.99] | 339 | 0.532 | 14.78% | 97.14% |

MiniLM minus word+char TF-IDF: **+1.71 pp macro-F1 (95% CI [0.81, 2.67])**, McNemar
p = 2.1 × 10⁻⁴. V1 reported a +2.98 pp gap. With equal tuning, word+char TF-IDF's test
macro-F1 rose by 1.36 pp (89.96% → 91.32%) while MiniLM's changed by +0.09 pp
(92.94% → 93.03%). Most of V1's gap therefore came from unequal tuning.

### Escalation (threshold chosen on OOF training predictions for ≥ 97% auto-routed accuracy)

| | Threshold | Coverage (auto-routed) | Auto-routed accuracy |
|---|---:|---:|---:|
| OOF (training, used to choose) | 0.665 | 88.18% | 97.01% |
| Test (secondary) | 0.665 | 89.45% | 96.99% (target missed by 0.01 pp) |

The test-set coverage table in `RESULTS.md` §4 shows the trade-off. For example, at
threshold 0.80, 83.4% of messages are auto-routed at 98.1% accuracy.

### Weak spots (from OOF and test error analysis)

- Lowest per-intent F1 is around 0.78–0.84: `transfer_not_received_by_recipient`,
  `balance_not_updated_after_bank_transfer`, `pending_transfer`,
  `lost_or_stolen_card`, `compromised_card`, `topping_up_by_card`.
- The most frequent confusions are between semantically adjacent intents:
  `card_arrival ↔ card_delivery_estimate`,
  `card_payment_wrong_exchange_rate ↔ wrong_exchange_rate_for_cash_withdrawal`,
  `declined_transfer ↔ failed_transfer`, `top_up_failed ↔ top_up_reverted`.
  Several of these mistakes lead to similar downstream handling, but the business cost
  of each confusion has not been assessed.

### Latency and resources (measured on one 4-vCPU Linux container, CPU only)

| Model | Single message p50 / p95 / p99 | Throughput at batch 256 | Load time | Peak memory | Size |
|---|---|---:|---:|---:|---:|
| minilm | 5.57 / 8.04 / 9.83 ms | ≈480 msg/s | 5.0 s | ≈990 MB | 87 MB |
| tfidf_word_char | 1.37 / 1.55 / 1.85 ms | ≈13,400 msg/s | 0.24 s | ≈176 MB | 12 MB |

These are machine-dependent measurements, not service-level guarantees.

## Ethical considerations and risks

- **Misrouting cost.** A wrong intent can delay resolution of time-sensitive issues such
  as a lost or stolen card, a compromised card or an unrecognised payment. Some of these
  intents are among the weakest (F1 ≈ 0.83–0.84 OOF). Consider forcing escalation, or
  using a stricter threshold, for safety-critical intents.
- **Unseen populations.** Performance on non-native English, dialects, typos beyond those
  in the data, or other customer groups has not been measured. Fairness across user
  groups cannot be assessed: the dataset has no demographic information.
- **Overconfidence.** Confidence is a model probability, not a guarantee. MiniLM is
  reasonably calibrated in aggregate (ECE ≈ 3%), but individual high-confidence errors
  occur (`analysis/error_examples_*`).
- **Privacy.** Customer messages may contain personal data. The model does not store
  inputs, but any service around it must handle logs accordingly.

## Limitations

See [`methodology.md`](methodology.md) §12–13 and [`data_card.md`](data_card.md). In
short:

- an offline benchmark only;
- no out-of-scope detection;
- the test set was previously examined;
- the escalation target is an assumption, and the threshold was not re-validated on
  production traffic;
- MiniLM is not bit-reproducible across hardware;
- no drift monitoring or retraining procedure exists yet.

## Maintenance

To retrain: `banking77 all` (about 5–6 minutes on 4 vCPUs, about 3 GB peak RAM). Any
change to data, configuration or pins produces a new `reports/v2/` and new bundle
manifests. Review the `RESULTS.md` diff before promoting a model.
