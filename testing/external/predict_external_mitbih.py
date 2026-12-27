import os
import sys
import json
import numpy as np
import pandas as pd
import tensorflow as tf


# ============================================================
# MIT-BIH EXTERNAL ECG PREDICTION ENGINE
# ============================================================

BASE_DIR = r"S:\ECG_Multimodel"

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "mitbih",
    "mitbih_cnn_bilstm_best_v1.keras"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "results",
    "mitbih"
)

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# CLASS INFORMATION
# ============================================================

CLASS_NAMES = {
    0: "N",
    1: "S",
    2: "V",
    3: "F",
    4: "Q"
}

CLASS_DESCRIPTIONS = {
    0: "Normal beat",
    1: "Supraventricular ectopic beat",
    2: "Ventricular ectopic beat",
    3: "Fusion beat",
    4: "Unknown or paced beat"
}


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print("=" * 70)
    print("MIT-BIH EXTERNAL ECG PREDICTION ENGINE V1")
    print("=" * 70)

    print("\nBase directory:")
    print(BASE_DIR)

    print("\nModel:")
    print(MODEL_PATH)

    print("\nExpected ECG shape:")
    print("(300, 1)")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    print("\n[OK] Model file found")

    print("\nLoading model...")

    model = tf.keras.models.load_model(MODEL_PATH)

    print("[OK] Model loaded successfully")

    print("\nModel input shape:")
    print(model.input_shape)

    print("\nModel output shape:")
    print(model.output_shape)

    return model


# ============================================================
# LOAD EXTERNAL CSV
# ============================================================

def load_ecg_csv(file_path):

    print("\n" + "=" * 70)
    print("STEP 1 - LOADING EXTERNAL MIT-BIH ECG")
    print("=" * 70)

    print("\nInput ECG:")
    print(file_path)

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"ECG file not found:\n{file_path}"
        )

    print("[OK] ECG file found")

    print("\nReading CSV...")

    try:
        df = pd.read_csv(
            file_path,
            header=None
        )

    except Exception as e:

        raise ValueError(
            f"Could not read ECG CSV: {e}"
        )

    print("\nCSV shape:")
    print(df.shape)

    print("\nFirst few rows:")

    print(
        df.head()
    )

    return df


# ============================================================
# PREPARE ECG
# ============================================================

def prepare_ecg(df):

    print("\n" + "=" * 70)
    print("STEP 2 - PREPARING ECG SIGNAL")
    print("=" * 70)

    # Convert everything to numeric
    numeric_df = df.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Remove completely empty columns
    numeric_df = numeric_df.dropna(
        axis=1,
        how="all"
    )

    # Remove rows containing NaN
    numeric_df = numeric_df.dropna(
        axis=0,
        how="any"
    )

    print("\nNumeric CSV shape:")
    print(numeric_df.shape)

    if numeric_df.shape[1] == 0:
        raise ValueError(
            "No numeric ECG data found."
        )

    # --------------------------------------------------------
    # MIT-BIH expects ONE lead
    # --------------------------------------------------------

    if numeric_df.shape[1] > 1:

        print("\nMultiple columns detected.")

        print(
            "Using the first numeric column as the ECG lead."
        )

        ecg = numeric_df.iloc[:, 0].values

    else:

        ecg = numeric_df.iloc[:, 0].values

    ecg = np.asarray(
        ecg,
        dtype=np.float32
    )

    print("\nSelected ECG shape:")
    print(ecg.shape)

    # --------------------------------------------------------
    # Numerical validation
    # --------------------------------------------------------

    if np.isnan(ecg).any():
        raise ValueError(
            "ECG contains NaN values."
        )

    if np.isinf(ecg).any():
        raise ValueError(
            "ECG contains Inf values."
        )

    print("\n[PASS] No NaN values")
    print("[PASS] No Inf values")

    # --------------------------------------------------------
    # Standardize to 300 samples
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STEP 3 - STANDARDIZING ECG LENGTH")
    print("=" * 70)

    original_samples = len(ecg)

    print("\nOriginal samples:")
    print(original_samples)

    if original_samples < 300:

        print(
            "\nSignal shorter than 300 samples."
        )

        print(
            "Zero-padding signal."
        )

        padded = np.zeros(
            300,
            dtype=np.float32
        )

        padded[:original_samples] = ecg

        ecg = padded

    elif original_samples > 300:

        print(
            "\nSignal longer than 300 samples."
        )

        print(
            "Using first 300 samples."
        )

        ecg = ecg[:300]

    else:

        print(
            "\nSignal already contains exactly 300 samples."
        )

    print("\nFinal ECG shape:")
    print(ecg.shape)

    return ecg


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_ecg(ecg):

    print("\n" + "=" * 70)
    print("STEP 4 - ECG NORMALIZATION")
    print("=" * 70)

    mean = np.mean(ecg)
    std = np.std(ecg)

    print("\nBefore normalization:")

    print("Mean:", mean)
    print("Std :", std)

    if std < 1e-8:

        print(
            "\nWARNING: Very small standard deviation."
        )

        std = 1.0

    ecg = (
        ecg - mean
    ) / std

    print("\nAfter normalization:")

    print(
        "Mean:",
        np.mean(ecg)
    )

    print(
        "Std :",
        np.std(ecg)
    )

    print(
        "\n[OK] ECG normalization complete"
    )

    return ecg.astype(
        np.float32
    )


# ============================================================
# PREDICTION
# ============================================================

def predict(model, ecg):

    print("\n" + "=" * 70)
    print("STEP 5 - RUNNING ECG PREDICTION")
    print("=" * 70)

    model_input = ecg.reshape(
        1,
        300,
        1
    )

    print("\nModel input shape:")
    print(model_input.shape)

    if model_input.shape != (
        1,
        300,
        1
    ):

        raise ValueError(
            f"Invalid model input shape: "
            f"{model_input.shape}"
        )

    print(
        "[PASS] Model input shape validated"
    )

    probabilities = model.predict(
        model_input,
        verbose=0
    )[0]

    predicted_id = int(
        np.argmax(probabilities)
    )

    predicted_class = (
        CLASS_NAMES[predicted_id]
    )

    description = (
        CLASS_DESCRIPTIONS[predicted_id]
    )

    confidence = float(
        probabilities[predicted_id]
    )

    print("\nPrediction probabilities:")

    for class_id in range(5):

        print(
            f"{CLASS_NAMES[class_id]:5s}: "
            f"{probabilities[class_id] * 100:.2f}%"
        )

    print("\n" + "-" * 70)
    print("PREDICTION RESULT")
    print("-" * 70)

    print("\nPredicted class:")
    print(predicted_class)

    print("\nDescription:")
    print(description)

    print("\nConfidence:")
    print(
        f"{confidence * 100:.2f}%"
    )

    if confidence >= 0.80:

        confidence_level = "High"

    elif confidence >= 0.60:

        confidence_level = "Moderate"

    else:

        confidence_level = "Low"

    print("\nConfidence level:")
    print(confidence_level)

    return {
        "predicted_class_id": predicted_id,
        "predicted_class": predicted_class,
        "description": description,
        "confidence": confidence,
        "confidence_level": confidence_level,
        "probabilities": {
            CLASS_NAMES[i]: float(
                probabilities[i]
            )
            for i in range(5)
        }
    }


# ============================================================
# SAVE RESULT
# ============================================================

def save_result(result, input_file):

    output_path = os.path.join(
        RESULTS_DIR,
        "external_prediction_v1.json"
    )

    result["input_file"] = input_file

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=4
        )

    print("\nResult saved:")
    print(output_path)


# ============================================================
# MAIN
# ============================================================

def main():

    if len(sys.argv) < 2:

        print(
            "\nUsage:"
        )

        print(
            "python predict_external_mitbih.py "
            "<ecg.csv>"
        )

        sys.exit(1)

    input_file = sys.argv[1]

    try:

        model = load_model()

        df = load_ecg_csv(
            input_file
        )

        ecg = prepare_ecg(
            df
        )

        ecg = normalize_ecg(
            ecg
        )

        result = predict(
            model,
            ecg
        )

        save_result(
            result,
            input_file
        )

        print("\n" + "=" * 70)
        print("EXTERNAL MIT-BIH ECG PREDICTION COMPLETE")
        print("=" * 70)

        print("\nPredicted class:")
        print(
            result["predicted_class"]
        )

        print("\nConfidence:")
        print(
            f"{result['confidence'] * 100:.2f}%"
        )

        print("\nIMPORTANT:")
        print(
            "This model is a research prototype "
            "and should not be used as a medical diagnosis."
        )

    except Exception as e:

        print("\n" + "=" * 70)
        print("ERROR")
        print("=" * 70)

        print("\n", str(e))

        sys.exit(1)


if __name__ == "__main__":
    main()