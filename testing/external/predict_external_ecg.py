"""
======================================================================
PTB-XL EXTERNAL ECG PREDICTION ENGINE
======================================================================

Purpose:
    Predict cardiac abnormality class from an external 12-lead ECG CSV.

Model:
    PTB-XL CNN-BiLSTM V3

Expected input:
    CSV containing 12 ECG leads.

Expected final signal shape:
    (5000, 12)

Classes:
    0 - NORM
    1 - MI
    2 - HYP
    3 - CD
    4 - STTC

======================================================================
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import tensorflow as tf


# =====================================================================
# CONFIGURATION
# =====================================================================

BASE_DIR = r"S:\ECG_Multimodel"

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "ptbxl_cnn_bilstm_best_v3.keras"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "results",
    "ptbxl"
)

CLASS_NAMES = [
    "NORM",
    "MI",
    "HYP",
    "CD",
    "STTC"
]

CLASS_DESCRIPTIONS = {
    "NORM": "Normal ECG",
    "MI": "Myocardial Infarction",
    "HYP": "Hypertrophy",
    "CD": "Conduction Disturbance",
    "STTC": "ST/T Change"
}

EXPECTED_SAMPLES = 5000
EXPECTED_LEADS = 12


# =====================================================================
# PRINT HEADER
# =====================================================================

print("=" * 70)
print("PTB-XL EXTERNAL ECG PREDICTION ENGINE V1")
print("=" * 70)

print("\nBase directory:")
print(BASE_DIR)

print("\nModel:")
print(MODEL_PATH)

print("\nExpected ECG shape:")
print(f"({EXPECTED_SAMPLES}, {EXPECTED_LEADS})")


# =====================================================================
# CHECK MODEL
# =====================================================================

print("\n" + "=" * 70)
print("STEP 1 - MODEL VERIFICATION")
print("=" * 70)

if not os.path.exists(MODEL_PATH):
    print("[ERROR] Model file not found.")
    print(MODEL_PATH)
    sys.exit(1)

print("[OK] Model file found")


# =====================================================================
# LOAD MODEL
# =====================================================================

print("\n" + "=" * 70)
print("STEP 2 - LOADING MODEL")
print("=" * 70)

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("[OK] Model loaded successfully")

except Exception as e:
    print("[ERROR] Could not load model.")
    print(str(e))
    sys.exit(1)


print("\nModel input shape:")
print(model.input_shape)

print("\nModel output shape:")
print(model.output_shape)


# =====================================================================
# GET CSV PATH
# =====================================================================

print("\n" + "=" * 70)
print("STEP 3 - SELECT EXTERNAL ECG")
print("=" * 70)

if len(sys.argv) >= 2:

    csv_path = sys.argv[1]

else:

    print("\nNo ECG file was provided.")

    print("\nUsage:")
    print(
        r"python .\testing\external\predict_external_ecg.py "
        r".\testing\external\patient_01.csv"
    )

    sys.exit(1)


csv_path = os.path.abspath(csv_path)

print("\nInput ECG:")
print(csv_path)


if not os.path.exists(csv_path):
    print("\n[ERROR] ECG file not found.")
    sys.exit(1)

print("[OK] ECG file found")


# =====================================================================
# LOAD CSV
# =====================================================================

print("\n" + "=" * 70)
print("STEP 4 - LOADING ECG CSV")
print("=" * 70)

try:

    df = pd.read_csv(csv_path)

except Exception as e:

    print("[ERROR] Could not read CSV.")
    print(str(e))
    sys.exit(1)


print("\nCSV shape:")
print(df.shape)

print("\nCSV columns:")
print(list(df.columns))


# =====================================================================
# REMOVE NON-NUMERIC COLUMNS
# =====================================================================

print("\n" + "=" * 70)
print("STEP 5 - PREPARING ECG SIGNAL")
print("=" * 70)

numeric_df = df.select_dtypes(include=[np.number])

print("\nNumeric columns detected:")
print(list(numeric_df.columns))

print("\nNumeric shape:")
print(numeric_df.shape)


# =====================================================================
# CHECK LEADS
# =====================================================================

if numeric_df.shape[1] < EXPECTED_LEADS:

    print("\n[ERROR]")
    print(
        f"At least {EXPECTED_LEADS} numeric ECG lead columns are required."
    )

    print("\nDetected:")
    print(numeric_df.shape[1])

    print("\nThe model expects:")
    print("12-lead ECG")

    sys.exit(1)


# =====================================================================
# SELECT FIRST 12 NUMERIC COLUMNS
# =====================================================================

signal = numeric_df.iloc[:, :EXPECTED_LEADS].values

print("\nSelected ECG signal shape:")
print(signal.shape)


# =====================================================================
# HANDLE SAMPLE LENGTH
# =====================================================================

print("\n" + "=" * 70)
print("STEP 6 - STANDARDIZING ECG LENGTH")
print("=" * 70)

original_samples = signal.shape[0]

print("\nOriginal samples:")
print(original_samples)

if original_samples > EXPECTED_SAMPLES:

    print(
        f"\nSignal longer than {EXPECTED_SAMPLES} samples."
    )

    print("Taking first 5000 samples.")

    signal = signal[:EXPECTED_SAMPLES, :]

elif original_samples < EXPECTED_SAMPLES:

    print(
        f"\nSignal shorter than {EXPECTED_SAMPLES} samples."
    )

    print("Zero-padding signal.")

    padded = np.zeros(
        (EXPECTED_SAMPLES, EXPECTED_LEADS),
        dtype=np.float32
    )

    padded[:original_samples, :] = signal

    signal = padded

else:

    print("\nSignal already contains 5000 samples.")


print("\nFinal signal shape:")
print(signal.shape)


# =====================================================================
# NUMERICAL VALIDATION
# =====================================================================

print("\n" + "=" * 70)
print("STEP 7 - NUMERICAL VALIDATION")
print("=" * 70)

signal = signal.astype(np.float32)

if np.isnan(signal).any():

    print("[WARNING] NaN values detected.")

    signal = np.nan_to_num(
        signal,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    print("[OK] NaN values replaced")

else:

    print("[PASS] No NaN values")


if np.isinf(signal).any():

    print("[WARNING] Infinite values detected.")

    signal = np.nan_to_num(
        signal,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    print("[OK] Infinite values replaced")

else:

    print("[PASS] No Inf values")


print("\nBefore normalization:")

print("Mean:", float(np.mean(signal)))
print("Std :", float(np.std(signal)))
print("Min :", float(np.min(signal)))
print("Max :", float(np.max(signal)))


# =====================================================================
# NORMALIZATION
# =====================================================================

print("\n" + "=" * 70)
print("STEP 8 - ECG NORMALIZATION")
print("=" * 70)

mean = np.mean(signal, axis=0, keepdims=True)

std = np.std(signal, axis=0, keepdims=True)

std = np.where(std < 1e-8, 1.0, std)

signal = (signal - mean) / std


print("[OK] ECG normalization complete")

print("\nAfter normalization:")

print("Mean:", float(np.mean(signal)))
print("Std :", float(np.std(signal)))


# =====================================================================
# ADD BATCH DIMENSION
# =====================================================================

signal = np.expand_dims(signal, axis=0)

print("\nModel input shape:")
print(signal.shape)


if signal.shape != (1, EXPECTED_SAMPLES, EXPECTED_LEADS):

    print("\n[ERROR] Final signal shape is incorrect.")

    print("Expected:")
    print((1, EXPECTED_SAMPLES, EXPECTED_LEADS))

    print("Actual:")
    print(signal.shape)

    sys.exit(1)

print("[PASS] Model input shape validated")


# =====================================================================
# RUN PREDICTION
# =====================================================================

print("\n" + "=" * 70)
print("STEP 9 - RUNNING ECG PREDICTION")
print("=" * 70)

try:

    probabilities = model.predict(
        signal,
        verbose=0
    )[0]

except Exception as e:

    print("[ERROR] Prediction failed.")
    print(str(e))
    sys.exit(1)


# =====================================================================
# VALIDATE PROBABILITIES
# =====================================================================

print("\nPrediction probabilities:")

for class_name, probability in zip(
    CLASS_NAMES,
    probabilities
):

    print(
        f"{class_name:<6}: "
        f"{probability * 100:.2f}%"
    )


# =====================================================================
# PREDICT CLASS
# =====================================================================

predicted_index = int(
    np.argmax(probabilities)
)

predicted_class = CLASS_NAMES[predicted_index]

confidence = float(
    probabilities[predicted_index]
)


# =====================================================================
# DISPLAY RESULT
# =====================================================================

print("\n" + "-" * 70)
print("PREDICTION RESULT")
print("-" * 70)

print("\nPredicted class:")
print(predicted_class)

print("\nDescription:")
print(CLASS_DESCRIPTIONS[predicted_class])

print("\nConfidence:")
print(f"{confidence * 100:.2f}%")


# =====================================================================
# CONFIDENCE INTERPRETATION
# =====================================================================

if confidence >= 0.80:

    confidence_level = "High"

elif confidence >= 0.60:

    confidence_level = "Moderate"

else:

    confidence_level = "Low"


print("\nConfidence level:")
print(confidence_level)


# =====================================================================
# CREATE RESULT
# =====================================================================

result = {

    "model": "PTBXL_CNN_BiLSTM_V3",

    "input_file": csv_path,

    "input_shape": [
        EXPECTED_SAMPLES,
        EXPECTED_LEADS
    ],

    "predicted_class": predicted_class,

    "description": CLASS_DESCRIPTIONS[
        predicted_class
    ],

    "confidence": confidence,

    "confidence_percent": confidence * 100,

    "confidence_level": confidence_level,

    "probabilities": {

        class_name: float(probability)

        for class_name, probability in zip(
            CLASS_NAMES,
            probabilities
        )

    }

}


# =====================================================================
# SAVE RESULT
# =====================================================================

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)

output_path = os.path.join(
    RESULTS_DIR,
    "external_prediction_v1.json"
)

with open(
    output_path,
    "w"
) as f:

    json.dump(
        result,
        f,
        indent=4
    )


# =====================================================================
# COMPLETE
# =====================================================================

print("\n" + "=" * 70)
print("EXTERNAL ECG PREDICTION COMPLETE")
print("=" * 70)

print("\nPredicted class:")
print(predicted_class)

print("\nConfidence:")
print(f"{confidence * 100:.2f}%")

print("\nResult saved:")
print(output_path)

print("\nIMPORTANT:")
print(
    "This model is a research prototype and should not be "
    "used as a medical diagnosis."
)

print("\n" + "=" * 70)