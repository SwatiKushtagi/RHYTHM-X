import pandas as pd
import numpy as np

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score
)

print("=" * 70)
print("PTB V2 DETAILED EVALUATION")
print("=" * 70)

path = r"models\ptb_predictions_v2.csv"

df = pd.read_csv(path)

y_true = df["true_class"].astype(int)
y_pred = df["predicted_class"].astype(int)

class_names = {
    0: "Sinus Rhythm",
    1: "Myocardial Infarction",
    2: "Coronary Artery Disease",
    3: "Other Cardiac Abnormality"
}

labels = [0, 1, 2, 3]

print("\nBasic Metrics")
print("-" * 70)

accuracy = accuracy_score(y_true, y_pred)
balanced_acc = balanced_accuracy_score(y_true, y_pred)

macro_precision = precision_score(
    y_true,
    y_pred,
    labels=labels,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_true,
    y_pred,
    labels=labels,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    labels=labels,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_true,
    y_pred,
    labels=labels,
    average="weighted",
    zero_division=0
)

print(f"Accuracy          : {accuracy:.4f}")
print(f"Balanced Accuracy : {balanced_acc:.4f}")
print(f"Macro Precision   : {macro_precision:.4f}")
print(f"Macro Recall      : {macro_recall:.4f}")
print(f"Macro F1          : {macro_f1:.4f}")
print(f"Weighted F1       : {weighted_f1:.4f}")


print("\nClassification Report")
print("-" * 70)

report = classification_report(
    y_true,
    y_pred,
    labels=labels,
    target_names=[class_names[i] for i in labels],
    digits=4,
    zero_division=0
)

print(report)


print("\nConfusion Matrix")
print("-" * 70)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=labels
)

print(cm)

print("\nRows = True Class")
print("Columns = Predicted Class")

print("\nClass mapping:")
for i in labels:
    print(f"{i} = {class_names[i]}")


print("\nPrediction Distribution")
print("-" * 70)

print(
    pd.Series(y_pred)
    .value_counts()
    .sort_index()
    .rename(index=class_names)
)


print("\nTrue Distribution")
print("-" * 70)

print(
    pd.Series(y_true)
    .value_counts()
    .sort_index()
    .rename(index=class_names)
)


# Per-class accuracy
print("\nPer-Class Accuracy")
print("-" * 70)

for i in labels:

    mask = y_true == i

    total = mask.sum()

    if total > 0:
        correct = (y_pred[mask] == i).sum()
        class_accuracy = correct / total
    else:
        class_accuracy = 0

    print(
        f"{class_names[i]:35s}: "
        f"{class_accuracy:.4f} "
        f"({correct}/{total})"
    )


# Save metrics
metrics = {
    "accuracy": accuracy,
    "balanced_accuracy": balanced_acc,
    "macro_precision": macro_precision,
    "macro_recall": macro_recall,
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1
}

pd.DataFrame([metrics]).to_csv(
    r"models\ptb_v2_metrics.csv",
    index=False
)

print("\nSaved:")
print(r"models\ptb_v2_metrics.csv")

print("\nEvaluation complete.")