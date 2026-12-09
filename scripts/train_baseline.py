import json
import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

SEED = 42
OUTPUT = Path("reports")
OUTPUT.mkdir(exist_ok=True)

data = pd.read_csv("data/raw/train.csv")
X_train, X_val, y_train, y_val = train_test_split(
    data["text"],
    data["category"],
    test_size=0.20,
    random_state=SEED,
    stratify=data["category"],
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
    ("classifier", LogisticRegression(max_iter=2000, random_state=SEED)),
])

start = time.perf_counter()
model.fit(X_train, y_train)
fit_seconds = time.perf_counter() - start

start = time.perf_counter()
predictions = model.predict(X_val)
predict_seconds = time.perf_counter() - start

metrics = {
    "experiment": "tfidf_logistic_regression_baseline",
    "seed": SEED,
    "train_examples": len(X_train),
    "validation_examples": len(X_val),
    "accuracy": accuracy_score(y_val, predictions),
    "macro_f1": f1_score(y_val, predictions, average="macro"),
    "fit_seconds": fit_seconds,
    "validation_prediction_seconds": predict_seconds,
    "config": {
        "ngram_range": [1, 2],
        "min_df": 2,
        "max_iter": 2000,
    },
}

(OUTPUT / "baseline_metrics.json").write_text(
    json.dumps(metrics, indent=2), encoding="utf-8"
)

pd.DataFrame(classification_report(
    y_val, predictions, output_dict=True, zero_division=0
)).transpose().to_csv(OUTPUT / "baseline_classification_report.csv")

pd.DataFrame({
    "text": X_val.reset_index(drop=True),
    "true_label": y_val.reset_index(drop=True),
    "predicted_label": predictions,
}).to_csv(OUTPUT / "baseline_validation_predictions.csv", index=False)

print(json.dumps(metrics, indent=2))
print("\nSaved metrics, classification report, and validation predictions.")
