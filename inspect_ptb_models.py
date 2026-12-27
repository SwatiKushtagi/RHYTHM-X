from pathlib import Path
import tensorflow as tf
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

print("=" * 70)
print("PTB MODEL INSPECTION")
print("=" * 70)

models = sorted(MODEL_DIR.glob("ptb_cnn_bilstm*.keras"))

if not models:
    print("❌ No PTB .keras models found.")
    raise SystemExit

for model_path in models:

    print("\n" + "-" * 70)
    print(f"MODEL: {model_path.name}")
    print("-" * 70)

    try:
        model = tf.keras.models.load_model(model_path, compile=False)

        print("Input shape :", model.input_shape)
        print("Output shape:", model.output_shape)
        print("Parameters  :", model.count_params())

        print("\nLayers:")
        for layer in model.layers:
            print(
                f"  {layer.name:35s} "
                f"{layer.__class__.__name__:25s}"
            )

    except Exception as e:
        print(f"❌ Could not load model: {e}")


print("\n")
print("=" * 70)
print("PTB PREDICTION FILES")
print("=" * 70)

prediction_files = sorted(MODEL_DIR.glob("ptb_predictions*.csv"))

if not prediction_files:
    print("No PTB prediction CSV files found.")
else:

    for csv_path in prediction_files:

        print("\n" + "-" * 70)
        print(f"FILE: {csv_path.name}")
        print("-" * 70)

        try:
            df = pd.read_csv(csv_path)

            print("Shape:", df.shape)
            print("Columns:", list(df.columns))

            print("\nFirst 5 rows:")
            print(df.head().to_string())

        except Exception as e:
            print(f"❌ Could not read CSV: {e}")


print("\n")
print("=" * 70)
print("INSPECTION COMPLETE")
print("=" * 70)