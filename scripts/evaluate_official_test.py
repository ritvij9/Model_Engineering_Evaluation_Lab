import json
import time
from pathlib import Path
from importlib.metadata import version

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

OUT = Path("reports")
OUT.mkdir(exist_ok=True)

train = pd.read_csv("data/raw/train.csv")
test = pd.read_csv("data/raw/test.csv")

X_train, y_train = train["text"], train["category"]
X_test, y_test = test["text"], test["category"]

results = []
timings = {}

# Model 1: Word + character TF-IDF
classical = Pipeline([
    ("features", FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5),
            min_df=2, max_features=200000
        )),
    ])),
    ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
])

start = time.perf_counter()
classical.fit(X_train, y_train)
timings["char_tfidf_fit_seconds"] = time.perf_counter() - start

start = time.perf_counter()
char_predictions = classical.predict(X_test)
timings["char_tfidf_test_prediction_seconds"] = time.perf_counter() - start

# Model 2: MiniLM embeddings + Logistic Regression (selected C=10)
encoder = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2", device="cpu"
)

start = time.perf_counter()
train_embeddings = encoder.encode(
    X_train.tolist(), batch_size=32,
    show_progress_bar=True, convert_to_numpy=True
)
test_embeddings = encoder.encode(
    X_test.tolist(), batch_size=32,
    show_progress_bar=True, convert_to_numpy=True
)
timings["minilm_embedding_generation_seconds"] = time.perf_counter() - start

classifier = LogisticRegression(C=10.0, max_iter=2000, random_state=42)
start = time.perf_counter()
classifier.fit(train_embeddings, y_train)
timings["minilm_classifier_fit_seconds"] = time.perf_counter() - start

start = time.perf_counter()
mini_predictions = classifier.predict(test_embeddings)
timings["minilm_test_prediction_seconds"] = time.perf_counter() - start

models = [
    ("word_char_tfidf", char_predictions),
    ("minilm_embeddings_logreg_C10", mini_predictions),
]

for name, predictions in models:
    results.append({
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "macro_f1": f1_score(y_test, predictions, average="macro"),
        "test_examples": len(y_test),
    })

    pd.DataFrame(classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )).transpose().to_csv(OUT / f"{name}_test_classification_report.csv")

    pd.DataFrame({
        "text": X_test,
        "true_label": y_test,
        "predicted_label": predictions,
    }).to_csv(OUT / f"{name}_test_predictions.csv", index=False)

comparison = pd.DataFrame(results)
comparison.to_csv(OUT / "official_test_comparison.csv", index=False)

summary = {
    "dataset": "BANKING77",
    "train_examples": len(train),
    "test_examples": len(test),
    "test_used_for_model_selection": False,
    "selected_minilm_C": 10.0,
    "metrics": results,
    "timings": timings,
    "versions": {
        package: version(package)
        for package in [
            "sentence-transformers", "scikit-learn",
            "datasets", "pandas"
        ]
    },
}

(OUT / "official_test_summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)

print("\n--- OFFICIAL TEST RESULTS ---")
print(comparison.to_string(index=False))
print("\n--- TIMINGS (seconds) ---")
print(json.dumps(timings, indent=2))
print("\nSaved official test metrics, reports, predictions, and configuration.")
