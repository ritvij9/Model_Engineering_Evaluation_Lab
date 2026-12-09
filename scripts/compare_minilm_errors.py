import pandas as pd

char = pd.read_csv("reports/char_tfidf_validation_predictions.csv")
mini = pd.read_csv("reports/minilm_validation_predictions.csv")

assert char["text"].equals(mini["text"]), "Validation examples differ."
assert char["true_label"].equals(mini["true_label"]), "True labels differ."

char_correct = char["true_label"] == char["predicted_label"]
mini_correct = mini["true_label"] == mini["predicted_label"]

print("--- DIRECT COMPARISON ---")
print("Character TF-IDF errors:", int((~char_correct).sum()))
print("MiniLM errors:", int((~mini_correct).sum()))
print("Character TF-IDF wrong -> MiniLM correct:",
      int((~char_correct & mini_correct).sum()))
print("Character TF-IDF correct -> MiniLM wrong:",
      int((char_correct & ~mini_correct).sum()))

errors = mini.loc[~mini_correct].copy()
errors.to_csv("reports/minilm_errors.csv", index=False)

print("\n--- MINILM: 10 WEAKEST INTENTS ---")
from sklearn.metrics import classification_report

report = pd.DataFrame(classification_report(
    mini["true_label"], mini["predicted_label"], output_dict=True,
    zero_division=0
)).transpose()

classes = report.drop(
    index=["accuracy", "macro avg", "weighted avg"], errors="ignore"
)
print(classes.sort_values("f1-score").head(10).to_string())

print("\n--- MOST COMMON MINILM CONFUSIONS ---")
pairs = (
    errors.groupby(["true_label", "predicted_label"])
    .size().sort_values(ascending=False).head(15)
)
print(pairs.to_string())

print("\nSaved MiniLM errors to reports/minilm_errors.csv")
