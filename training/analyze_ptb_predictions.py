import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix

PRED_PATH = r"models\ptb_predictions_v2.csv"

CLASS_NAMES = {
    0: "Sinus Rhythm",
    1: "Myocardial Infarction",
    2: "Coronary Artery Disease",
    3: "Other Cardiac Abnormality"
}

df = pd.read_csv(PRED_PATH)

print("=" * 70)
print("PTB PREDICTION ANALYSIS")
print("=" * 70)

print("\nTotal test records:", len(df))

print("\nTRUE CLASS DISTRIBUTION")
print(df["true_class_name"].value_counts())

print("\nPREDICTED CLASS DISTRIBUTION")
print(df["predicted_class_name"].value_counts())

print("\n" + "=" * 70)
print("TRUE → PREDICTED COUNTS")
print("=" * 70)

cross = pd.crosstab(
    df["true_class_name"],
    df["predicted_class_name"]
)

print(cross)

print("\n" + "=" * 70)
print("CORRECT / INCORRECT")
print("=" * 70)

df["correct"] = (
    df["true_class"] == df["predicted_class"]
)

print(df["correct"].value_counts())

print("\nAccuracy:",
      df["correct"].mean())

print("\n" + "=" * 70)
print("WRONG PREDICTIONS")
print("=" * 70)

wrong = df[~df["correct"]]

print(
    wrong[
        [
            "record",
            "true_class_name",
            "predicted_class_name",
            "age",
            "sex",
            "primary_diagnosis"
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 70)
print("WRONG PREDICTION COUNT BY TRUE CLASS")
print("=" * 70)

print(
    wrong["true_class_name"].value_counts()
)

print("\nAnalysis complete.")