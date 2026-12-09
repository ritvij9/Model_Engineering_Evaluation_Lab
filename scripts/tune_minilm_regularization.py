import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

SEED = 42
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
CACHE = Path("data/processed/minilm_embeddings.npz")
OUT = Path("reports")
OUT.mkdir(exist_ok=True)
CACHE.parent.mkdir(parents=True, exist_ok=True)

data = pd.read_csv("data/raw/train.csv")
X_train, X_val, y_train, y_val = train_test_split(
    data["text"], data["category"],
    test_size=0.20, random_state=SEED, stratify=data["category"]
)

if CACHE.exists():
    cached = np.load(CACHE)
    train_embeddings = cached["train_embeddings"]
    val_embeddings = cached["val_embeddings"]
    print("Loaded cached embeddings.")
else:
    encoder = SentenceTransformer(MODEL_ID, device="cpu")
    start = time.perf_counter()
    train_embeddings = encoder.encode(
        X_train.tolist(), batch_size=32,
        show_progress_bar=True, convert_to_numpy=True
    )
    val_embeddings = encoder.encode(
        X_val.tolist(), batch_size=32,
        show_progress_bar=True, convert_to_numpy=True
    )
    embedding_seconds = time.perf_counter() - start
    np.savez_compressed(
        CACHE,
        train_embeddings=train_embeddings,
        val_embeddings=val_embeddings,
    )
    print(f"Generated and cached embeddings in {embedding_seconds:.2f}s.")

results = []
for C in [0.01, 0.1, 1.0, 10.0]:
    model = LogisticRegression(C=C, max_iter=2000, random_state=SEED)
    start = time.perf_counter()
    model.fit(train_embeddings, y_train)
    fit_seconds = time.perf_counter() - start

    predictions = model.predict(val_embeddings)
    results.append({
        "C": C,
        "accuracy": accuracy_score(y_val, predictions),
        "macro_f1": f1_score(y_val, predictions, average="macro"),
        "classifier_fit_seconds": fit_seconds,
    })
    print(f"Completed C={C}")

results_df = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
results_df.to_csv(OUT / "minilm_regularization_results.csv", index=False)

print("\n--- REGULARIZATION RESULTS ---")
print(results_df.to_string(index=False))

best_C = float(results_df.iloc[0]["C"])
summary = {
    "experiment": "minilm_logistic_regression_regularization",
    "model_id": MODEL_ID,
    "seed": SEED,
    "selected_C": best_C,
    "selection_metric": "validation_macro_f1",
    "results": results,
}
(OUT / "minilm_regularization_summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)
print(f"\nSelected C on validation data: {best_C}")
