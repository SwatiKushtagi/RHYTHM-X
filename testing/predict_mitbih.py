import os
import sys
import json
import numpy as np
import tensorflow as tf


# ============================================================
# MIT-BIH REUSABLE ECG PREDICTION ENGINE V1
# ============================================================

BASE_DIR = r"S:\ECG_Multimodel"

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "mitbih",
    "mitbih_cnn_bilstm_best_v1.keras"
)

DATASET_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "mitbih_processed"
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
    print("MIT-BIH REUSABLE ECG PREDICTION ENGINE V1")
    print("=" * 70)

    print("\nBase directory:")
    print(BASE_DIR)

    print("\nModel path:")
    print(MODEL_PATH)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"MIT-BIH model not found:\n{MODEL_PATH}"
        )

    print("\n[OK] Model file found")

    print("\nLoading MIT-BIH CNN-BiLSTM model...")

    model = tf.keras.models.load_model(MODEL_PATH)

    print("[OK] Model loaded successfully")

    print("\nModel name:")
    print(model.name)

    print("\nModel input shape:")
    print(model.input_shape)

    print("\nModel output shape:")
    print(model.output_shape)

    return model


# ============================================================
# VALIDATE ECG
# ============================================================

def validate_ecg(ecg):

    print("\n" + "=" * 70)
    print("VALIDATING MIT-BIH ECG")
    print("=" * 70)

    ecg = np.asarray(ecg, dtype=np.float32)

    print("\nOriginal shape:")
    print(ecg.shape)

    # Flatten if necessary
    ecg = ecg.flatten()

    print("\nFlattened shape:")
    print(ecg.shape)

    # Check numerical values
    if np.isnan(ecg).any():
        raise ValueError("ECG contains NaN values.")

    if np.isinf(ecg).any():
        raise ValueError("ECG contains Inf values.")

    print("\n[PASS] No NaN values")
    print("[PASS] No Inf values")

    # MIT-BIH model expects exactly 300 samples
    if len(ecg) < 300:

        print("\nSignal shorter than 300 samples.")
        print("Zero-padding signal.")

        padded = np.zeros(300, dtype=np.float32)
        padded[:len(ecg)] = ecg
        ecg = padded

    elif len(ecg) > 300:

        print("\nSignal longer than 300 samples.")
        print("Using first 300 samples.")

        ecg = ecg[:300]

    print("\nFinal ECG shape:")
    print(ecg.shape)

    return ecg


# ============================================================
# NORMALIZE ECG
# ============================================================

def normalize_ecg(ecg):

    print("\n" + "=" * 70)
    print("NORMALIZING ECG")
    print("=" * 70)

    mean = np.mean(ecg)
    std = np.std(ecg)

    print("\nBefore normalization:")
    print("Mean:", mean)
    print("Std :", std)

    if std < 1e-8:
        std = 1.0

    ecg = (ecg - mean) / std

    print("\nAfter normalization:")
    print("Mean:", np.mean(ecg))
    print("Std :", np.std(ecg))

    return ecg.astype(np.float32)


# ============================================================
# PREDICTION
# ============================================================

def predict_ecg(model, ecg):

    print("\n" + "=" * 70)
    print("RUNNING MIT-BIH ECG PREDICTION")
    print("=" * 70)

    # Model expects:
    # (batch, 300, 1)

    model_input = ecg.reshape(1, 300, 1)

    print("\nModel input shape:")
    print(model_input.shape)

    if model_input.shape != (1, 300, 1):
        raise ValueError(
            f"Invalid model input shape: {model_input.shape}"
        )

    print("[PASS] Model input shape validated")

    probabilities = model.predict(
        model_input,
        verbose=0
    )[0]

    predicted_class = int(
        np.argmax(probabilities)
    )

    confidence = float(
        probabilities[predicted_class]
    )

    class_name = CLASS_NAMES[predicted_class]

    description = CLASS_DESCRIPTIONS[predicted_class]

    print("\nPrediction probabilities:")

    for class_id, probability in enumerate(probabilities):

        print(
            f"{CLASS_NAMES[class_id]:5s}: "
            f"{probability * 100:.2f}%"
        )

    print("\n" + "-" * 70)
    print("PREDICTION RESULT")
    print("-" * 70)

    print("\nPredicted class:")
    print(class_name)

    print("\nDescription:")
    print(description)

    print("\nConfidence:")
    print(f"{confidence * 100:.2f}%")

    return {
        "predicted_class_id": predicted_class,
        "predicted_class": class_name,
        "description": description,
        "confidence": confidence,
        "probabilities": {
            CLASS_NAMES[i]: float(probabilities[i])
            for i in range(len(probabilities))
        }
    }


# ============================================================
# TEST WITH MIT-BIH TEST SAMPLE
# ============================================================

def test_with_dataset(model):

    print("\n" + "=" * 70)
    print("TESTING WITH MIT-BIH TEST SAMPLE")
    print("=" * 70)

    x_test_path = os.path.join(
        DATASET_DIR,
        "X_test.npy"
    )

    y_test_path = os.path.join(
        DATASET_DIR,
        "y_test.npy"
    )

    print("\nLoading:")
    print(x_test_path)

    X_test = np.load(x_test_path)
    y_test = np.load(y_test_path)

    print("\nTest dataset shape:")
    print(X_test.shape)

    print("\nSelecting first MIT-BIH beat...")

    ecg = X_test[0]

    true_class_id = int(y_test[0])
    true_class = CLASS_NAMES[true_class_id]

    print("\nTrue class:")
    print(true_class)

    # Validation
    ecg = validate_ecg(ecg)

    # Normalize
    ecg = normalize_ecg(ecg)

    # Predict
    result = predict_ecg(model, ecg)

    predicted_class_id = result["predicted_class_id"]

    print("\n" + "=" * 70)
    print("SAMPLE VERIFICATION RESULT")
    print("=" * 70)

    print("\nTrue class:")
    print(true_class)

    print("\nPredicted class:")
    print(result["predicted_class"])

    print("\nCorrect:")
    print(predicted_class_id == true_class_id)

    return result


# ============================================================
# SAVE RESULT
# ============================================================

def save_result(result):

    output_path = os.path.join(
        RESULTS_DIR,
        "single_prediction_v1.json"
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


# ============================================================
# MAIN
# ============================================================

def main():

    try:

        model = load_model()

        result = test_with_dataset(model)

        save_result(result)

        print("\n" + "=" * 70)
        print("MIT-BIH PREDICTION ENGINE TEST COMPLETE")
        print("=" * 70)

        print("\nPredicted class:")
        print(result["predicted_class"])

        print("\nConfidence:")
        print(
            f"{result['confidence'] * 100:.2f}%"
        )

        print("\nNext step:")
        print(
            "Test the MIT-BIH engine with external ECG beat files."
        )

    except Exception as e:

        print("\n" + "=" * 70)
        print("ERROR")
        print("=" * 70)

        print("\n", str(e))

        sys.exit(1)


if __name__ == "__main__":
    main()