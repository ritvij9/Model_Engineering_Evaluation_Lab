import pandas as pd

base = pd.read_csv("reports/baseline_validation_predictions.csv")
improved = pd.read_csv("reports/char_tfidf_validation_predictions.csv")

for name, df in [
    ("BASELINE", base),
    ("WORD + CHARACTER TF-IDF", improved),
]:
    errors = df[df["true_label"] != df["predicted_label"]]
    print(f"\n--- {name} ---")
    print("Errors:", len(errors))
    print("Error rate:", f"{len(errors) / len(df):.2%}")
    print("\nMost common confusion pairs:")
    pairs = (
        errors.groupby(["true_label", "predicted_label"])
        .size()
        .sort_values(ascending=False)
        .head(10)
    )
    print(pairs.to_string())

print("\n--- DIRECT COMPARISON ---")
changed = base["predicted_label"] != improved["predicted_label"]
base_correct = base["true_label"] == base["predicted_label"]
improved_correct = improved["true_label"] == improved["predicted_label"]

print("Predictions changed:", int(changed.sum()))
print("Previously wrong, now correct:", int((~base_correct & improved_correct).sum()))
print("Previously correct, now wrong:", int((base_correct & ~improved_correct).sum()))
