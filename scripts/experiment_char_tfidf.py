import json
import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

SEED = 42
OUT = Path("reports")
OUT.mkdir(exist_ok=True)

data = pd.read_csv("data/raw/train.csv")
X_train, X_val, y_train, y_val = train_test_split(
    data["text"], data["category"],
    test_size=0.20, random_state=SEED, stratify=data["category"]
)

features = FeatureUnion([
    ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
    ("char", TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2,
        max_features=200000
    )),
])

model = Pipeline([
    ("features", features),
    ("classifier", LogisticRegression(max_iter=2000, random_state=SEED)),
])

start = time.perf_counter()
model.fit(X_train, y_train)
fit_seconds = time.perf_counter() - start

start = time.perf_counter()
predictions = model.predict(X_val)
predict_seconds = time.perf_counter() - start

result = {
    "experiment": "word_plus_char_tfidf_logistic_regression",
    "seed": SEED,
    "train_examples": len(X_train),
    "validation_examples": len(X_val),
    "accuracy": accuracy_score(y_val, predictions),
    "macro_f1": f1_score(y_val, predictions, average="macro"),
    "fit_seconds": fit_seconds,
    "validation_prediction_seconds": predict_seconds,
    "config": {
        "word_ngram_range": [1, 2],
        "char_analyzer": "char_wb",
        "char_ngram_range": [3, 5],
        "char_max_features": 200000,
        "min_df": 2,
        "max_iter": 2000,
    },
}

(OUT / "char_tfidf_metrics.json").write_text(
    json.dumps(result, indent=2), encoding="utf-8"
)
pd.DataFrame({
    "text": X_val.reset_index(drop=True),
    "true_label": y_val.reset_index(drop=True),
    "predicted_label": predictions,
}).to_csv(OUT / "char_tfidf_validation_predictions.csv", index=False)

baseline = json.loads((OUT / "baseline_metrics.json").read_text(encoding="utf-8"))
comparison = pd.DataFrame([
    {"model": baseline["experiment"], "accuracy": baseline["accuracy"],
     "macro_f1": baseline["macro_f1"], "fit_seconds": baseline["fit_seconds"]},
    {"model": result["experiment"], "accuracy": result["accuracy"],
     "macro_f1": result["macro_f1"], "fit_seconds": result["fit_seconds"]},
])
comparison.to_csv(OUT / "baseline_comparison.csv", index=False)

print(json.dumps(result, indent=2))
print("\n--- BASELINE VS EXPERIMENT ---")
print(comparison.to_string(index=False))
