import pandas as pd

report = pd.read_csv(
    "reports/baseline_classification_report.csv",
    index_col=0,
)
predictions = pd.read_csv(
    "reports/baseline_validation_predictions.csv",
)

# Show the 10 intent classes with the lowest F1 scores.
classes = report.loc[
    ~report.index.isin(["accuracy", "macro avg", "weighted avg"])
].copy()

classes["f1-score"] = pd.to_numeric(classes["f1-score"])
classes["support"] = pd.to_numeric(classes["support"])

print("\n--- 10 WEAKEST INTENTS BY F1 ---")
print(classes.sort_values("f1-score").head(10).to_string())

# Find the most frequent incorrect prediction pairs.
errors = predictions[
    predictions["true_label"] != predictions["predicted_label"]
]

print(f"\n--- ERROR SUMMARY ---")
print(f"Validation examples: {len(predictions)}")
print(f"Incorrect predictions: {len(errors)}")
print(f"Observed error rate: {len(errors) / len(predictions):.2%}")

print("\n--- MOST COMMON CONFUSIONS ---")
pairs = (
    errors.groupby(["true_label", "predicted_label"])
    .size()
    .sort_values(ascending=False)
    .head(15)
)
print(pairs.to_string())

# Save errors for subsequent investigation.
errors.to_csv("reports/baseline_errors.csv", index=False)
print("\nSaved misclassified examples to reports/baseline_errors.csv")

# Show examples from the most frequent confusion pair.
if not pairs.empty:
    true_label, predicted_label = pairs.index[0]
    examples = errors[
        (errors["true_label"] == true_label)
        & (errors["predicted_label"] == predicted_label)
    ].head(5)

    print(f"\n--- EXAMPLES: {true_label} -> {predicted_label} ---")
    for _, row in examples.iterrows():
        print("-", row["text"])
