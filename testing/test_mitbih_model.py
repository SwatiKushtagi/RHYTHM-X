import os
import json
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize


# ==============================================================
# MIT-BIH MODEL INDEPENDENT VERIFICATION
# ==============================================================

BASE_DIR = r"S:\ECG_Multimodel"

DATA_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "mitbih_processed"
)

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


CLASS_NAMES = [
    "N",
    "S",
    "V",
    "F",
    "Q"
]

CLASS_DESCRIPTIONS = {
    "N": "Normal",
    "S": "Supraventricular ectopic",
    "V": "Ventricular ectopic",
    "F": "Fusion",
    "Q": "Unknown/Paced"
}


print("=" * 70)
print("MIT-BIH CNN-BiLSTM INDEPENDENT VERIFICATION")
print("=" * 70)

print("\nBase directory:")
print(BASE_DIR)

print("\nDataset directory:")
print(DATA_DIR)

print("\nModel path:")
print(MODEL_PATH)


# ==============================================================
# STEP 1 - FILE VERIFICATION
# ==============================================================

print("\n" + "=" * 70)
print("STEP 1 - FILE VERIFICATION")
print("=" * 70)

required_files = [
    MODEL_PATH,
    os.path.join(DATA_DIR, "X_test.npy"),
    os.path.join(DATA_DIR, "y_test.npy")
]

all_files_ok = True

for file_path in required_files:

    if os.path.exists(file_path):

        size_mb = os.path.getsize(file_path) / (1024 * 1024)

        print(f"[OK] {file_path}")
        print(f"     Size: {size_mb:.2f} MB")

    else:

        print(f"[ERROR] Missing:")
        print(f"        {file_path}")

        all_files_ok = False


if not all_files_ok:
    raise FileNotFoundError(
        "Required MIT-BIH verification files are missing."
    )


# ==============================================================
# STEP 2 - LOAD TEST DATA
# ==============================================================

print("\n" + "=" * 70)
print("STEP 2 - LOADING TEST DATA")
print("=" * 70)

X_test = np.load(
    os.path.join(DATA_DIR, "X_test.npy")
)

y_test = np.load(
    os.path.join(DATA_DIR, "y_test.npy")
)

print("\nX_test shape:")
print(X_test.shape)

print("\ny_test shape:")
print(y_test.shape)


# ==============================================================
# STEP 3 - DATA VALIDATION
# ==============================================================

print("\n" + "=" * 70)
print("STEP 3 - TEST DATA VALIDATION")
print("=" * 70)

expected_samples = 300

if X_test.ndim == 2:

    print("[PASS] Raw MIT-BIH test shape:")
    print(X_test.shape)

elif X_test.ndim == 3:

    print("[PASS] MIT-BIH test data already has channel dimension:")
    print(X_test.shape)

else:

    raise ValueError(
        f"Unexpected X_test dimensions: {X_test.shape}"
    )


print("\nExpected number of samples per beat:")
print(expected_samples)

print("Actual:")
print(X_test.shape[1])

if X_test.shape[1] == expected_samples:
    print("[PASS] Sample length")
else:
    print("[ERROR] Incorrect sample length")


print("\nExpected labels:")
print("0, 1, 2, 3, 4")

print("Actual labels:")
print(np.unique(y_test))

if np.all(np.isin(y_test, [0, 1, 2, 3, 4])):
    print("[PASS] Labels are within range 0-4")
else:
    raise ValueError("Invalid labels detected.")


# ==============================================================
# STEP 4 - NUMERICAL VALIDATION
# ==============================================================

print("\n" + "=" * 70)
print("STEP 4 - NUMERICAL VALIDATION")
print("=" * 70)

print("\nChecking NaN values...")

if np.isnan(X_test).any():
    print("[FAIL] NaN values detected")
else:
    print("[PASS] No NaN values")


print("\nChecking Inf values...")

if np.isinf(X_test).any():
    print("[FAIL] Inf values detected")
else:
    print("[PASS] No Inf values")


print("\nTest mean:")
print(float(np.mean(X_test)))

print("\nTest standard deviation:")
print(float(np.std(X_test)))

print("\nTest minimum:")
print(float(np.min(X_test)))

print("\nTest maximum:")
print(float(np.max(X_test)))


# ==============================================================
# STEP 5 - CLASS DISTRIBUTION
# ==============================================================

print("\n" + "=" * 70)
print("STEP 5 - TEST CLASS DISTRIBUTION")
print("=" * 70)

unique_labels, counts = np.unique(
    y_test,
    return_counts=True
)

for label, count in zip(unique_labels, counts):

    name = CLASS_NAMES[int(label)]

    print(
        f"{int(label)} - {name:<3} : {count:6d} | "
        f"{CLASS_DESCRIPTIONS[name]}"
    )


# ==============================================================
# STEP 6 - LOAD MODEL
# ==============================================================

print("\n" + "=" * 70)
print("STEP 6 - LOADING MIT-BIH BEST MODEL")
print("=" * 70)

print("\nLoading:")
print(MODEL_PATH)

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("\n[OK] Model loaded successfully")


print("\nModel name:")
print(model.name)

print("\nModel input shape:")
print(model.input_shape)

print("\nModel output shape:")
print(model.output_shape)

print("\nTotal parameters:")
print(model.count_params())


# ==============================================================
# STEP 7 - PREPARE INPUT
# ==============================================================

print("\n" + "=" * 70)
print("STEP 7 - PREPARING TEST INPUT")
print("=" * 70)

if X_test.ndim == 2:

    X_input = X_test[..., np.newaxis]

else:

    X_input = X_test


print("\nOriginal shape:")
print(X_test.shape)

print("\nModel input shape:")
print(X_input.shape)


expected_input = (
    None,
    300,
    1
)

if X_input.shape[1:] == expected_input[1:]:

    print("[PASS] Model input shape")

else:

    raise ValueError(
        f"Input shape mismatch. "
        f"Expected {expected_input}, "
        f"got {X_input.shape}"
    )


# ==============================================================
# STEP 8 - GENERATE PREDICTIONS
# ==============================================================

print("\n" + "=" * 70)
print("STEP 8 - GENERATING PREDICTIONS")
print("=" * 70)

print("\nRunning model prediction...")

probabilities = model.predict(
    X_input,
    batch_size=256,
    verbose=1
)

print("\nPrediction array shape:")
print(probabilities.shape)


predicted_labels = np.argmax(
    probabilities,
    axis=1
)

print("\nPredicted labels shape:")
print(predicted_labels.shape)


# ==============================================================
# STEP 9 - PREDICTION VALIDATION
# ==============================================================

print("\n" + "=" * 70)
print("STEP 9 - PREDICTION VALIDATION")
print("=" * 70)

if probabilities.shape == (len(y_test), 5):

    print("[PASS] Prediction shape")

else:

    print("[FAIL] Prediction shape")


if np.all(probabilities >= 0) and np.all(probabilities <= 1):

    print("[PASS] Prediction probabilities between 0 and 1")

else:

    print("[FAIL] Invalid probabilities")


# ==============================================================
# STEP 10 - ACCURACY
# ==============================================================

print("\n" + "=" * 70)
print("STEP 10 - TEST ACCURACY")
print("=" * 70)

accuracy = accuracy_score(
    y_test,
    predicted_labels
)

print(f"\nTest Accuracy : {accuracy:.4f}")
print(f"Test Accuracy : {accuracy * 100:.2f}%")


# ==============================================================
# STEP 11 - CLASSIFICATION REPORT
# ==============================================================

print("\n" + "=" * 70)
print("STEP 11 - CLASSIFICATION REPORT")
print("=" * 70)

report = classification_report(
    y_test,
    predicted_labels,
    labels=[0, 1, 2, 3, 4],
    target_names=CLASS_NAMES,
    zero_division=0
)

print("\n")
print(report)


report_path = os.path.join(
    RESULTS_DIR,
    "verification_classification_report_v1.txt"
)

with open(report_path, "w") as f:

    f.write(
        "MIT-BIH CNN-BiLSTM INDEPENDENT VERIFICATION\n"
    )

    f.write("=" * 70 + "\n\n")

    f.write(
        f"Test Accuracy: {accuracy * 100:.2f}%\n\n"
    )

    f.write(report)


print("\nClassification report saved:")
print(report_path)


# ==============================================================
# STEP 12 - CONFUSION MATRIX
# ==============================================================

print("\n" + "=" * 70)
print("STEP 12 - CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(
    y_test,
    predicted_labels,
    labels=[0, 1, 2, 3, 4]
)

print("\n")
print(cm)


cm_path = os.path.join(
    RESULTS_DIR,
    "verification_confusion_matrix_v1.npy"
)

np.save(
    cm_path,
    cm
)

print("\nConfusion matrix saved:")
print(cm_path)


# ==============================================================
# STEP 13 - ROC-AUC
# ==============================================================

print("\n" + "=" * 70)
print("STEP 13 - ROC-AUC")
print("=" * 70)

try:

    y_test_binary = label_binarize(
        y_test,
        classes=[0, 1, 2, 3, 4]
    )

    auc_scores = []

    for i, class_name in enumerate(CLASS_NAMES):

        try:

            auc = roc_auc_score(
                y_test_binary[:, i],
                probabilities[:, i]
            )

            auc_scores.append(auc)

            print(
                f"{class_name:<3}: {auc:.4f}"
            )

        except ValueError:

            print(
                f"{class_name:<3}: unavailable"
            )

    if len(auc_scores) > 0:

        macro_auc = np.mean(auc_scores)

        print(
            f"\nMacro ROC-AUC: {macro_auc:.4f}"
        )

    else:

        macro_auc = None

except Exception as e:

    print(
        f"[WARNING] ROC-AUC calculation failed: {e}"
    )

    macro_auc = None


# ==============================================================
# STEP 14 - SAVE SUMMARY
# ==============================================================

print("\n" + "=" * 70)
print("STEP 14 - SAVING VERIFICATION SUMMARY")
print("=" * 70)

summary = {

    "model": "MITBIH_CNN_BiLSTM",

    "model_path": MODEL_PATH,

    "input_shape": str(model.input_shape),

    "output_shape": str(model.output_shape),

    "test_samples": int(len(y_test)),

    "test_accuracy": float(accuracy),

    "test_accuracy_percent": float(
        accuracy * 100
    ),

    "macro_roc_auc": (
        float(macro_auc)
        if macro_auc is not None
        else None
    ),

    "class_names": CLASS_NAMES

}


summary_path = os.path.join(
    RESULTS_DIR,
    "verification_summary_v1.json"
)

with open(summary_path, "w") as f:

    json.dump(
        summary,
        f,
        indent=4
    )


print("\nVerification summary saved:")
print(summary_path)


# ==============================================================
# COMPLETE
# ==============================================================

print("\n" + "=" * 70)
print("MIT-BIH MODEL VERIFICATION COMPLETE")
print("=" * 70)

print(
    f"\nTest Accuracy : {accuracy * 100:.2f}%"
)

if macro_auc is not None:

    print(
        f"Macro ROC-AUC : {macro_auc:.4f}"
    )

print("\nNext step:")
print("Build the reusable MIT-BIH prediction engine.")

print("=" * 70)