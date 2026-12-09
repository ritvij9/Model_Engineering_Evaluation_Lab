import json
import time
from pathlib import Path
from importlib.metadata import version

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

SEED = 42
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
OUT = Path("reports")
OUT.mkdir(exist_ok=True)

data = pd.read_csv("data/raw/train.csv")
X_train, X_val, y_train, y_val = train_test_split(
    data["text"], data["category"],
    test_size=0.20,
    random_state=SEED,
    stratify=data["category"],
)

print(f"Loading pretrained model: {MODEL_ID}")
encoder = SentenceTransformer(MODEL_ID, device="cpu")

start = time.perf_counter()
train_embeddings = encoder.encode(
    X_train.tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
)
val_embeddings = encoder.encode(
    X_val.tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
)
embedding_seconds = time.perf_counter() - start

classifier = LogisticRegression(max_iter=2000, random_state=SEED)
start = time.perf_counter()
classifier.fit(train_embeddings, y_train)
fit_seconds = time.perf_counter() - start

start = time.perf_counter()
predictions = classifier.predict(val_embeddings)
predict_seconds = time.perf_counter() - start

result = {
    "experiment": "minilm_embeddings_logistic_regression",
    "model_id": MODEL_ID,
    "seed": SEED,
    "train_examples": len(X_train),
    "validation_examples": len(X_val),
    "embedding_dimensions": int(train_embeddings.shape[1]),
    "accuracy": accuracy_score(y_val, predictions),
    "macro_f1": f1_score(y_val, predictions, average="macro"),
    "embedding_generation_seconds": embedding_seconds,
    "classifier_fit_seconds": fit_seconds,
    "validation_prediction_seconds": predict_seconds,
    "versions": {
        package: version(package)
        for package in ["sentence-transformers", "scikit-learn", "datasets", "pandas"]
    },
}

(OUT / "minilm_metrics.json").write_text(
    json.dumps(result, indent=2), encoding="utf-8"
)

pd.DataFrame({
    "text": X_val.reset_index(drop=True),
    "true_label": y_val.reset_index(drop=True),
    "predicted_label": predictions,
}).to_csv(OUT / "minilm_validation_predictions.csv", index=False)

baseline = json.loads(
    (OUT / "baseline_metrics.json").read_text(encoding="utf-8")
)
char_model = json.loads(
    (OUT / "char_tfidf_metrics.json").read_text(encoding="utf-8")
)

comparison = pd.DataFrame([
    {
        "model": baseline["experiment"],
        "accuracy": baseline["accuracy"],
        "macro_f1": baseline["macro_f1"],
        "fit_seconds": baseline["fit_seconds"],
    },
    {
        "model": char_model["experiment"],
        "accuracy": char_model["accuracy"],
        "macro_f1": char_model["macro_f1"],
        "fit_seconds": char_model["fit_seconds"],
    },
    {
        "model": result["experiment"],
        "accuracy": result["accuracy"],
        "macro_f1": result["macro_f1"],
        "fit_seconds": embedding_seconds + fit_seconds,
    },
])

comparison.to_csv(OUT / "model_comparison.csv", index=False)

print("\n--- PRETRAINED MODEL RESULTS ---")
print(json.dumps(result, indent=2))
print("\n--- MODEL COMPARISON ---")
print(comparison.to_string(index=False))
