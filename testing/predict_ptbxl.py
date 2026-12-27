
"""
======================================================================
PTB-XL REUSABLE ECG PREDICTION ENGINE
======================================================================

Purpose:
    Load the verified PTB-XL CNN-BiLSTM V3 model and make predictions
    on individual preprocessed ECG recordings.

Model:
    PTBXL_CNN_BiLSTM V3

Input:
    ECG signal with shape:
        (5000, 12)

    or:
        (1, 5000, 12)

Classes:
    0 - NORM
    1 - MI
    2 - HYP
    3 - CD
    4 - STTC

======================================================================
"""

import os
import json
import numpy as np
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

DATASET_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "ptbxl_processed"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "results",
    "ptbxl"
)

os.makedirs(RESULTS_DIR, exist_ok=True)


# =====================================================================
# CLASS DEFINITIONS
# =====================================================================

CLASS_NAMES = {
    0: "NORM",
    1: "MI",
    2: "HYP",
    3: "CD",
    4: "STTC"
}


CLASS_DESCRIPTIONS = {
    "NORM": "Normal ECG",
    "MI": "Myocardial Infarction",
    "HYP": "Hypertrophy",
    "CD": "Conduction Disturbance",
    "STTC": "ST/T Change"
}


# =====================================================================
# LOAD MODEL
# =====================================================================

def load_model():

    print("=" * 70)
    print("LOADING PTB-XL V3 MODEL")
    print("=" * 70)

    print("\nModel path:")
    print(MODEL_PATH)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"\n[ERROR] Model not found:\n{MODEL_PATH}"
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    print("\n[OK] Model loaded successfully")

    print("\nModel name:")
    print(model.name)

    print("\nInput shape:")
    print(model.input_shape)

    print("\nOutput shape:")
    print(model.output_shape)

    return model


# =====================================================================
# VALIDATE ECG SIGNAL
# =====================================================================

def validate_ecg(ecg):

    print("\n" + "=" * 70)
    print("VALIDATING ECG SIGNAL")
    print("=" * 70)

    ecg = np.asarray(ecg, dtype=np.float32)

    print("\nOriginal shape:")
    print(ecg.shape)

    # ---------------------------------------------------------------
    # Accept:
    #
    # (5000, 12)
    # (1, 5000, 12)
    # ---------------------------------------------------------------

    if ecg.ndim == 2:

        if ecg.shape != (5000, 12):
            raise ValueError(
                "\n[ERROR] ECG must have shape (5000, 12).\n"
                f"Received: {ecg.shape}"
            )

        ecg = np.expand_dims(ecg, axis=0)

    elif ecg.ndim == 3:

        if ecg.shape[1:] != (5000, 12):
            raise ValueError(
                "\n[ERROR] ECG must have shape (N, 5000, 12).\n"
                f"Received: {ecg.shape}"
            )

    else:

        raise ValueError(
            "\n[ERROR] ECG must be 2D or 3D.\n"
            f"Received dimensions: {ecg.ndim}"
        )

    # ---------------------------------------------------------------
    # Numerical validation
    # ---------------------------------------------------------------

    if np.isnan(ecg).any():
        raise ValueError(
            "\n[ERROR] ECG contains NaN values."
        )

    if np.isinf(ecg).any():
        raise ValueError(
            "\n[ERROR] ECG contains Inf values."
        )

    print("\nValidated shape:")
    print(ecg.shape)

    print("\nMean:")
    print(float(np.mean(ecg)))

    print("\nStandard deviation:")
    print(float(np.std(ecg)))

    print("\nMinimum:")
    print(float(np.min(ecg)))

    print("\nMaximum:")
    print(float(np.max(ecg)))

    print("\n[PASS] ECG signal validation")

    return ecg


# =====================================================================
# NORMALIZATION
# =====================================================================

def normalize_ecg(ecg):

    """
    Normalize an ECG using standard-score normalization.

    IMPORTANT:
    The PTB-XL processed dataset used standardized ECG signals.
    This function ensures the incoming ECG is numerically normalized
    before inference.
    """

    print("\n" + "=" * 70)
    print("NORMALIZING ECG")
    print("=" * 70)

    ecg = ecg.astype(np.float32)

    mean = np.mean(ecg)
    std = np.std(ecg)

    if std < 1e-8:
        raise ValueError(
            "\n[ERROR] ECG standard deviation is too small."
        )

    ecg = (ecg - mean) / std

    print("\nNormalization statistics:")
    print(f"Input mean : {mean:.6f}")
    print(f"Input std  : {std:.6f}")

    print("\nAfter normalization:")
    print(f"Mean : {np.mean(ecg):.6f}")
    print(f"Std  : {np.std(ecg):.6f}")

    print("\n[OK] ECG normalization complete")

    return ecg


# =====================================================================
# PREDICTION
# =====================================================================

def predict_ecg(model, ecg):

    print("\n" + "=" * 70)
    print("RUNNING ECG PREDICTION")
    print("=" * 70)

    probabilities = model.predict(
        ecg,
        verbose=0
    )

    probabilities = probabilities[0]

    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(
        probabilities[predicted_index]
    )

    print("\nPrediction probabilities:")

    for index, probability in enumerate(probabilities):

        class_name = CLASS_NAMES[index]

        print(
            f"{class_name:5s} : "
            f"{probability * 100:.2f}%"
        )

    print("\n" + "-" * 70)

    print("PREDICTION RESULT")

    print("-" * 70)

    print(
        f"\nPredicted class : {predicted_class}"
    )

    print(
        f"Description     : "
        f"{CLASS_DESCRIPTIONS[predicted_class]}"
    )

    print(
        f"Confidence      : "
        f"{confidence * 100:.2f}%"
    )

    return {
        "predicted_class": predicted_class,
        "class_index": predicted_index,
        "description": CLASS_DESCRIPTIONS[predicted_class],
        "confidence": confidence,
        "probabilities": {
            CLASS_NAMES[i]: float(probabilities[i])
            for i in range(len(probabilities))
        }
    }


# =====================================================================
# SAVE RESULT
# =====================================================================

def save_prediction_result(result):

    output_path = os.path.join(
        RESULTS_DIR,
        "single_prediction_v3.json"
    )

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

    print("\nPrediction result saved:")
    print(output_path)


# =====================================================================
# TEST WITH PTB-XL TEST SAMPLE
# =====================================================================

def test_with_ptbxl_sample(model):

    print("\n" + "=" * 70)
    print("TESTING WITH PTB-XL TEST SAMPLE")
    print("=" * 70)

    test_path = os.path.join(
        DATASET_DIR,
        "X_test.npy"
    )

    labels_path = os.path.join(
        DATASET_DIR,
        "y_test.npy"
    )

    if not os.path.exists(test_path):

        raise FileNotFoundError(
            f"\n[ERROR] X_test.npy not found:\n{test_path}"
        )

    print("\nLoading:")
    print(test_path)

    X_test = np.load(
        test_path,
        mmap_mode="r"
    )

    y_test = np.load(
        labels_path
    )

    print("\nTest dataset shape:")
    print(X_test.shape)

    print("\nSelecting first test ECG...")

    ecg = X_test[0]

    true_label = int(y_test[0])

    print(
        f"\nTrue class: "
        f"{CLASS_NAMES[true_label]}"
    )

    # ---------------------------------------------------------------
    # IMPORTANT
    #
    # X_test.npy is already normalized by the preprocessing pipeline.
    # Therefore we do NOT normalize it again here.
    # ---------------------------------------------------------------

    ecg = validate_ecg(ecg)

    result = predict_ecg(
        model,
        ecg
    )

    result["true_class"] = CLASS_NAMES[true_label]

    result["correct"] = (
        result["class_index"] == true_label
    )

    print("\n" + "=" * 70)
    print("SAMPLE VERIFICATION RESULT")
    print("=" * 70)

    print(
        f"\nTrue class      : "
        f"{result['true_class']}"
    )

    print(
        f"Predicted class : "
        f"{result['predicted_class']}"
    )

    print(
        f"Correct         : "
        f"{result['correct']}"
    )

    save_prediction_result(result)

    return result


# =====================================================================
# MAIN
# =====================================================================

def main():

    print("=" * 70)
    print("PTB-XL REUSABLE ECG PREDICTION ENGINE V3")
    print("=" * 70)

    print("\nBase directory:")
    print(BASE_DIR)

    # ---------------------------------------------------------------
    # STEP 1
    # ---------------------------------------------------------------

    model = load_model()

    # ---------------------------------------------------------------
    # STEP 2
    # Test prediction using an existing PTB-XL test sample
    # ---------------------------------------------------------------

    result = test_with_ptbxl_sample(model)

    # ---------------------------------------------------------------
    # FINAL
    # ---------------------------------------------------------------

    print("\n" + "=" * 70)
    print("PREDICTION ENGINE TEST COMPLETE")
    print("=" * 70)

    print(
        f"\nTrue class      : "
        f"{result['true_class']}"
    )

    print(
        f"Predicted class : "
        f"{result['predicted_class']}"
    )

    print(
        f"Confidence      : "
        f"{result['confidence'] * 100:.2f}%"
    )

    print(
        "\nNext step:"
    )

    print(
        "Test the engine with external ECG files."
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "The current model expects a 12-lead ECG signal "
        "with 5000 samples per lead."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()

