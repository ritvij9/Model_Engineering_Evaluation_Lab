# Data Card — BANKING77 (as used in this project)

## Summary

| Field | Value |
|---|---|
| Dataset | BANKING77 (PolyAI) |
| Task | Single-label intent classification, 77 intents |
| Language | English |
| License | Creative Commons Attribution 4.0 (CC BY 4.0) |
| Source used | `banking_data/train.csv`, `banking_data/test.csv` from [PolyAI-LDN/task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets) |
| Also published at | [huggingface.co/datasets/PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77) |
| Paper | Casanueva et al. (2020), *Efficient Intent Detection with Dual Sentence Encoders*, [arXiv:2003.04807](https://arxiv.org/abs/2003.04807) |
| Redistributed here? | **No.** CSVs are downloaded by `banking77 download` and are git-ignored. The 77 label names are shipped in `src/banking77/resources/labels.txt` for validation. |

## Integrity pins

Every load checks the file's SHA-256 against `configs/v2.toml`. A mismatch is a hard error.

| File | Rows | SHA-256 |
|---|---:|---|
| `data/raw/train.csv` | 10,003 | `b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b` |
| `data/raw/test.csv` | 3,080 | `d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d` |

The download URL tracks the source repository's `master` branch. Reproducibility is guaranteed by the checksums, not the URL: if the upstream file ever changes, `banking77 download` fails instead of silently using different data.

## Schema and validation (`banking77 validate-data`)

- Columns: `text` (customer message), `category` (intent label). Both are read as strings with `keep_default_na=False`, so messages such as `NA` or `null` stay text.
- The following are rejected: missing columns, missing values, empty or whitespace-only texts, unexpected row counts, labels outside the 77-label set, and intents with no examples.
- **Labels are kept byte for byte.** Two labels break the dataset's own naming pattern and are deliberately left unchanged: `Refund_not_showing_up` (capital R) and `reverted_card_payment?` (trailing `?`). Any consumer that maps intents to workflows must use these exact strings.

## Measured statistics

| Statistic | Train | Test |
|---|---:|---:|
| Rows | 10,003 | 3,080 |
| Intents | 77 | 77 (same set) |
| Examples per intent (min / median / max) | 35 / 127 / 187 | 40 / 40 / 40 |
| Words per message (min / median / mean / max) | 2 / 10 / 11.9 / 79 | 2 / 9 / 11.0 / 69 |
| Longest message (characters) | 433 | 368 |
| Messages containing a newline | 10 | 3 |
| Messages with non-ASCII characters | 52 | 9 |

The training set is **imbalanced** (smallest: `contactless_not_working` 35, `virtual_card_not_working` 41; largest: `card_payment_fee_charged` 187). The test set is **balanced** at 40 per intent, so test accuracy and test macro-F1 nearly coincide, while training-set metrics weight intents differently. Macro-F1 is the selection metric because it weights every intent equally.

## Overlap and leakage checks (measured)

| Check | Exact text | Normalized text¹ |
|---|---:|---:|
| Duplicate rows within train | 0 | 9 |
| Duplicate rows within test | 0 | 1 |
| Test rows whose text also occurs in train | 0 | 11 (0.36% of test) |
| Texts with conflicting labels (train ∪ test) | 0 | 0 |

¹ Lowercased, punctuation removed, whitespace collapsed.

The 11 near-duplicate test rows differ from their training counterparts only in case or punctuation, and each has the same label. Their effect on test accuracy is at most 0.36 percentage points. They are kept, to stay comparable with published BANKING77 results.

## Splits used in this project

| Purpose | Data | Notes |
|---|---|---|
| Model selection (V2) | Official training set, 5-fold stratified CV, seed 42 | Folds are fingerprinted (SHA-256 recorded in `reports/v2/cv/selection.json`) |
| Escalation threshold (V2) | Out-of-fold predictions on the training set | No test data involved |
| Final fit (V2) | Full official training set | |
| Benchmark (V1 and V2) | Official test set | **Already examined in V1**; a secondary historical benchmark in V2 (see `docs/methodology.md`) |
| V1 selection (historical) | One 80/20 stratified holdout of the training set, seed 42 | |

## Known limitations of the data

- A single domain (retail-banking customer queries) and a single language (English). Messages are short. No conversation context is included.
- **There is no out-of-scope class.** Every message is assumed to belong to one of the 77 intents, so a model trained on this data always picks one of them, even for unrelated text.
- Several intents are semantically very close (for example `card_arrival` and `card_delivery_estimate`, or `balance_not_updated_after_bank_transfer` and `transfer_timing`). Some messages are arguably ambiguous between them.
- The label distribution of real traffic is unknown. The balanced test set says nothing about the per-intent error *rates* users would actually experience.
- Upstream annotation procedure and quality: refer to the paper. This project did not audit individual labels.

## Attribution

Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., and Vulić, I. (2020). *Efficient Intent Detection with Dual Sentence Encoders*. https://arxiv.org/abs/2003.04807 — Dataset licensed under CC BY 4.0.
