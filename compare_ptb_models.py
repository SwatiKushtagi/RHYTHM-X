from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

print("=" * 75)
print("PTB MODEL PERFORMANCE COMPARISON")
print("=" * 75)

files = [
    "ptb_predictions_v2.csv",
    "ptb_predictions_v3.csv",
    "ptb_predictions_v4.csv",
    "ptb_predictions_v5.csv",
    "ptb_predictions_v5_1.csv",
    "ptb_predictions_v5_2.csv",
]

results = []

for filename in files:

    path = MODEL_DIR / filename

    if not path.exists():
        continue

    try:
        df = pd.read_csv(path)

        if "correct" in df.columns:
            accuracy = df["correct"].mean() * 100

        elif "true_class" in df.columns and "predicted_class" in df.columns:
            accuracy = (
                df["true_class"].astype(str)
                == df["predicted_class"].astype(str)
            ).mean() * 100

        else:
            accuracy = None

        results.append({
            "file": filename,
            "rows": len(df),
            "accuracy": accuracy
        })

    except Exception as e:
        print(f"Could not process {filename}: {e}")


print()

if results:

    print(f"{'Prediction File':35s} {'Samples':>10s} {'Accuracy':>15s}")
    print("-" * 75)

    for r in results:

        acc = (
            f"{r['accuracy']:.2f}%"
            if r["accuracy"] is not None
            else "N/A"
        )

        print(
            f"{r['file']:35s} "
            f"{r['rows']:>10} "
            f"{acc:>15}"
        )

    valid = [
        r for r in results
        if r["accuracy"] is not None
    ]

    if valid:

        best = max(
            valid,
            key=lambda x: x["accuracy"]
        )

        print()
        print("=" * 75)
        print("BEST PTB MODEL")
        print("=" * 75)

        print("Prediction file :", best["file"])
        print(f"Accuracy        : {best['accuracy']:.2f}%")

        model_name = best["file"].replace(
            "ptb_predictions_",
            "ptb_cnn_bilstm_"
        ).replace(
            ".csv",
            ".keras"
        )

        print("Likely model    :", model_name)

print()
print("=" * 75)
print("COMPARISON COMPLETE")
print("=" * 75)