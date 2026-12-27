"""
============================================================
PTB-XL V3 MODEL INDEPENDENT VERIFICATION
============================================================

Purpose:
    Independently verify the saved PTB-XL CNN-BiLSTM V3 model.

This script:
    1. Loads the saved V3 best model
    2. Loads PTB-XL test data
    3. Validates input shapes and labels
    4. Generates predictions
    5. Calculates test accuracy
    6. Generates classification report
    7. Generates confusion matrix
    8. Calculates ROC-AUC
    9. Saves verification results

Expected V3 result:
    Test accuracy should be approximately 76.24%

============================================================
"""

import os
import json
import numpy as np
import tensorflow as tf

from tensorflow import keras

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from sklearn.preprocessing import label_binarize


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"S:\ECG_Multimodel"

DATASET_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "ptbxl_processed"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "results",
    "ptbxl"
)


# V3 model
MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ptbxl_cnn_bilstm_best_v3.keras"
)


# Test dataset
X_TEST_PATH = os.path.join(
    DATASET_DIR,
    "X_test.npy"
)

Y_TEST_PATH = os.path.join(
    DATASET_DIR,
    "y_test.npy"
)


# Output files
REPORT_PATH = os.path.join(
    RESULTS_DIR,
    "verification_report_v3.txt"
)

CONFUSION_PATH = os.path.join(
    RESULTS_DIR,
    "verification_confusion_matrix_v3.npy"
)

SUMMARY_PATH = os.path.join(
    RESULTS_DIR,
    "verification_summary_v3.json"
)


# Class names
CLASS_NAMES = [
    "NORM",
    "MI",
    "HYP",
    "CD",
    "STTC"
]

NUM_CLASSES = 5


# ============================================================
# HELPER FUNCTION
# ============================================================

def print_section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# START
# ============================================================

print_section("PTB-XL V3 MODEL INDEPENDENT VERIFICATION")

print("Base directory:")
print(BASE_DIR)

print()
print("Dataset directory:")
print(DATASET_DIR)

print()
print("Model path:")
print(MODEL_PATH)

print()
print("Results directory:")
print(RESULTS_DIR)


# ============================================================
# CREATE RESULTS DIRECTORY
# ============================================================

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# STEP 1 - FILE VERIFICATION
# ============================================================

print_section("STEP 1 - FILE VERIFICATION")

required_files = {
    "V3 best model": MODEL_PATH,
    "X_test.npy": X_TEST_PATH,
    "y_test.npy": Y_TEST_PATH
}

all_files_ok = True

for name, path in required_files.items():

    if os.path.exists(path):
        print(f"[OK] {name}")
        print(f"     {path}")
    else:
        print(f"[ERROR] {name} NOT FOUND")
        print(f"        {path}")
        all_files_ok = False


if not all_files_ok:

    print()
    print("[ERROR] Required files are missing.")
    print("Please check the paths above.")
    raise FileNotFoundError(
        "One or more required files were not found."
    )


# ============================================================
# STEP 2 - LOAD TEST DATA
# ============================================================

print_section("STEP 2 - LOADING TEST DATA")

print("Loading X_test.npy...")

X_test = np.load(
    X_TEST_PATH,
    allow_pickle=False
)

print("Loading y_test.npy...")

y_test = np.load(
    Y_TEST_PATH,
    allow_pickle=False
)


print()
print("X_test shape:")
print(X_test.shape)

print()
print("y_test shape:")
print(y_test.shape)


# ============================================================
# STEP 3 - DATA VALIDATION
# ============================================================

print_section("STEP 3 - TEST DATA VALIDATION")


# Shape validation

expected_X_shape = (1650, 5000, 12)
expected_y_shape = (1650,)

print("Expected X_test shape:")
print(expected_X_shape)

print("Actual X_test shape:")
print(X_test.shape)

if X_test.shape == expected_X_shape:
    print("[PASS] X_test shape")
else:
    print("[WARNING] X_test shape differs from expected shape")


print()
print("Expected y_test shape:")
print(expected_y_shape)

print("Actual y_test shape:")
print(y_test.shape)

if y_test.shape == expected_y_shape:
    print("[PASS] y_test shape")
else:
    print("[WARNING] y_test shape differs from expected shape")


# ============================================================
# LABEL VALIDATION
# ============================================================

print()
print("Unique labels:")

unique_labels = np.unique(y_test)

print(unique_labels)

if np.all(np.isin(unique_labels, [0, 1, 2, 3, 4])):
    print("[PASS] Labels are within range 0-4")
else:
    print("[WARNING] Unexpected labels detected")


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print_section("TEST CLASS DISTRIBUTION")

for class_id, class_name in enumerate(CLASS_NAMES):

    count = int(np.sum(y_test == class_id))

    print(
        f"{class_id} - {class_name:<5} : {count}"
    )


# ============================================================
# NUMERICAL VALIDATION
# ============================================================

print_section("NUMERICAL VALIDATION")

print("Checking for NaN values...")

if np.isnan(X_test).any():

    print("[ERROR] NaN values detected")

else:

    print("[PASS] No NaN values")


print()
print("Checking for Inf values...")

if np.isinf(X_test).any():

    print("[ERROR] Infinite values detected")

else:

    print("[PASS] No Inf values")


print()
print("Test mean:")
print(float(np.mean(X_test)))

print()
print("Test standard deviation:")
print(float(np.std(X_test)))

print()
print("Test minimum:")
print(float(np.min(X_test)))

print()
print("Test maximum:")
print(float(np.max(X_test)))


# ============================================================
# STEP 4 - LOAD MODEL
# ============================================================

print_section("STEP 4 - LOADING V3 BEST MODEL")

print("Loading:")
print(MODEL_PATH)

model = keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print()
print("[OK] V3 model loaded successfully")


# ============================================================
# MODEL INFORMATION
# ============================================================

print_section("MODEL INFORMATION")

print("Model name:")
print(model.name)

print()
print("Model input shape:")
print(model.input_shape)

print()
print("Model output shape:")
print(model.output_shape)

print()
print("Total parameters:")
print(model.count_params())


# ============================================================
# MODEL SHAPE VALIDATION
# ============================================================

print_section("MODEL SHAPE VALIDATION")

expected_input_shape = (None, 5000, 12)
expected_output_shape = (None, 5)

if model.input_shape == expected_input_shape:

    print("[PASS] Model input shape")

else:

    print("[WARNING] Model input shape:")
    print(model.input_shape)


if model.output_shape == expected_output_shape:

    print("[PASS] Model output shape")

else:

    print("[WARNING] Model output shape:")
    print(model.output_shape)


# ============================================================
# STEP 5 - GENERATE PREDICTIONS
# ============================================================

print_section("STEP 5 - GENERATING PREDICTIONS")

print("Running model prediction...")
print()

predicted_probabilities = model.predict(
    X_test,
    batch_size=32,
    verbose=1
)

print()
print("[OK] Predictions generated")

print()
print("Prediction array shape:")
print(predicted_probabilities.shape)


# ============================================================
# PREDICTION VALIDATION
# ============================================================

print_section("PREDICTION VALIDATION")

if predicted_probabilities.shape == (len(X_test), NUM_CLASSES):

    print("[PASS] Prediction shape")

else:

    print("[WARNING] Unexpected prediction shape")


# Check probability range

if (
    np.all(predicted_probabilities >= 0)
    and
    np.all(predicted_probabilities <= 1)
):

    print("[PASS] Prediction probabilities are between 0 and 1")

else:

    print("[WARNING] Prediction probabilities outside expected range")


# ============================================================
# CONVERT PROBABILITIES TO CLASS PREDICTIONS
# ============================================================

y_pred = np.argmax(
    predicted_probabilities,
    axis=1
)


print()
print("Predicted labels shape:")
print(y_pred.shape)


# ============================================================
# STEP 6 - ACCURACY
# ============================================================

print_section("STEP 6 - TEST ACCURACY")

accuracy = accuracy_score(
    y_test,
    y_pred
)

print(f"Test Accuracy: {accuracy:.4f}")
print(f"Test Accuracy (%): {accuracy * 100:.2f}%")


# ============================================================
# STEP 7 - CLASSIFICATION REPORT
# ============================================================

print_section("STEP 7 - CLASSIFICATION REPORT")

report = classification_report(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)

print(report)


# ============================================================
# STEP 8 - CONFUSION MATRIX
# ============================================================

print_section("STEP 8 - CONFUSION MATRIX")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES))
)

print(cm)

np.save(
    CONFUSION_PATH,
    cm
)

print()
print("Confusion matrix saved:")
print(CONFUSION_PATH)


# ============================================================
# STEP 9 - PER-CLASS RECALL
# ============================================================

print_section("STEP 9 - PER-CLASS RESULTS")

report_dict = classification_report(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0
)

for class_name in CLASS_NAMES:

    precision = report_dict[class_name]["precision"]
    recall = report_dict[class_name]["recall"]
    f1 = report_dict[class_name]["f1-score"]

    print(
        f"{class_name:<5} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )


# ============================================================
# STEP 10 - ROC-AUC
# ============================================================

print_section("STEP 10 - ROC-AUC")

try:

    y_test_binary = label_binarize(
        y_test,
        classes=list(range(NUM_CLASSES))
    )

    roc_auc_values = {}

    for i, class_name in enumerate(CLASS_NAMES):

        try:

            auc_value = roc_auc_score(
                y_test_binary[:, i],
                predicted_probabilities[:, i]
            )

            roc_auc_values[class_name] = float(auc_value)

            print(
                f"{class_name:<5} : {auc_value:.4f}"
            )

        except ValueError:

            roc_auc_values[class_name] = None

            print(
                f"{class_name:<5} : unavailable"
            )


    macro_roc_auc = roc_auc_score(
        y_test_binary,
        predicted_probabilities,
        average="macro",
        multi_class="ovr"
    )

    print()
    print(
        f"Macro ROC-AUC: {macro_roc_auc:.4f}"
    )

except Exception as e:

    print()
    print("[WARNING] ROC-AUC calculation failed")
    print(str(e))

    roc_auc_values = {}
    macro_roc_auc = None


# ============================================================
# STEP 11 - SAVE VERIFICATION REPORT
# ============================================================

print_section("STEP 11 - SAVING VERIFICATION REPORT")

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "PTB-XL V3 MODEL INDEPENDENT VERIFICATION\n"
    )

    f.write(
        "=" * 70 + "\n\n"
    )

    f.write(
        f"Model: {MODEL_PATH}\n\n"
    )

    f.write(
        f"Test samples: {len(X_test)}\n"
    )

    f.write(
        f"Input shape: {X_test.shape}\n"
    )

    f.write(
        f"Model input shape: {model.input_shape}\n"
    )

    f.write(
        f"Model output shape: {model.output_shape}\n\n"
    )

    f.write(
        f"Test Accuracy: {accuracy:.6f}\n"
    )

    f.write(
        f"Test Accuracy (%): {accuracy * 100:.2f}%\n\n"
    )

    f.write(
        "CLASSIFICATION REPORT\n"
    )

    f.write(
        "=" * 70 + "\n"
    )

    f.write(report)

    f.write(
        "\n\nCONFUSION MATRIX\n"
    )

    f.write(
        "=" * 70 + "\n"
    )

    f.write(
        np.array2string(cm)
    )

    f.write(
        "\n\nROC-AUC\n"
    )

    f.write(
        "=" * 70 + "\n"
    )

    for class_name, value in roc_auc_values.items():

        if value is not None:

            f.write(
                f"{class_name}: {value:.6f}\n"
            )

        else:

            f.write(
                f"{class_name}: unavailable\n"
            )

    if macro_roc_auc is not None:

        f.write(
            f"\nMacro ROC-AUC: {macro_roc_auc:.6f}\n"
        )


print()
print("Verification report saved:")
print(REPORT_PATH)


# ============================================================
# STEP 12 - SAVE JSON SUMMARY
# ============================================================

print_section("STEP 12 - SAVING VERIFICATION SUMMARY")

summary = {

    "model": "PTB-XL CNN-BiLSTM V3",

    "model_path": MODEL_PATH,

    "test_samples": int(len(X_test)),

    "input_shape": list(X_test.shape),

    "model_input_shape": [
        None,
        5000,
        12
    ],

    "model_output_shape": [
        None,
        5
    ],

    "accuracy": float(accuracy),

    "accuracy_percent": float(
        accuracy * 100
    ),

    "classes": CLASS_NAMES,

    "classification_report": report_dict,

    "confusion_matrix": cm.tolist(),

    "roc_auc": roc_auc_values,

    "macro_roc_auc": (
        float(macro_roc_auc)
        if macro_roc_auc is not None
        else None
    )

}


with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )


print()
print("Verification summary saved:")
print(SUMMARY_PATH)


# ============================================================
# FINAL RESULT
# ============================================================

print_section("V3 MODEL VERIFICATION COMPLETE")

print(f"Test Accuracy : {accuracy * 100:.2f}%")

if macro_roc_auc is not None:

    print(
        f"Macro ROC-AUC : {macro_roc_auc:.4f}"
    )

print()

if accuracy >= 0.74:

    print(
        "[PASS] V3 model performance is consistent "
        "with the previous experiment."
    )

else:

    print(
        "[WARNING] Accuracy is lower than expected."
    )

    print(
        "Check preprocessing and dataset consistency."
    )


print()
print("Generated files:")
print(REPORT_PATH)
print(CONFUSION_PATH)
print(SUMMARY_PATH)

print()
print("=" * 70)
print("NEXT STEP: BUILD THE REUSABLE PTB-XL PREDICTION ENGINE")
print("=" * 70)