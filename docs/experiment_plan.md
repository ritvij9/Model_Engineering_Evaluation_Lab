# Model Engineering & Evaluation Lab

> **Historical V1 plan.** Preserved as written. The V2 protocol is in
> [`methodology.md`](methodology.md).


## 1. Business Problem
Classify banking customer-support messages into one of 77 intents
to support automated message routing.

## 2. Dataset
- Name: BANKING77
- Source: https://huggingface.co/datasets/PolyAI/banking77
- Original paper: https://arxiv.org/abs/2003.04807
- Reported size: 13,083 queries
- License: CC BY 4.0
- Language: English

## 3. Planned Experiments

### Experiment A: Classical Baseline
TF-IDF features with Logistic Regression.

### Experiment B: Pretrained Representation
Use a general-purpose pretrained sentence-embedding model
with a Logistic Regression classifier trained on BANKING77.

### Experiment C: Error Analysis
Inspect macro-F1, accuracy, per-class metrics, confusion
patterns, and representative misclassified examples.

### Experiment D: Controlled Improvement
Choose one change based on baseline results and error analysis.
Compare it against the unchanged reference configuration.

## 4. Evaluation Design
- Preserve the official test set for final evaluation.
- Split the official training data into training and validation sets.
- Use validation results for model and configuration selection.
- Evaluate competing approaches on identical test examples.
- Record random seeds, configurations, software versions,
  metrics, inference latency, and resource usage where feasible.

## 5. Constraints
- Windows and VS Code development environment.
- Approximately 16 GB RAM.
- Intel CPU; no assumed CUDA-capable GPU.
- Prefer reproducible, CPU-feasible experiments.

## 6. Evidence Policy
Do not report unmeasured metrics or claim an improvement
without verified experimental results.
Document limitations and unsuccessful experiments.
