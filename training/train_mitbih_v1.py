# ================================================================
# MIT-BIH CNN-BiLSTM TRAINING V1
# ================================================================
# Purpose:
#   Train a 5-class CNN-BiLSTM model on the preprocessed MIT-BIH
#   heartbeat dataset.
#
# Input:
#   X_train.npy : (N, 300)
#   X_val.npy   : (N, 300)
#   X_test.npy  : (N, 300)
#
# Classes:
#   0 = N = Normal
#   1 = S = Supraventricular ectopic
#   2 = V = Ventricular ectopic
#   3 = F = Fusion
#   4 = Q = Unknown/Paced
# ================================================================

import os
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize


warnings.filterwarnings("ignore")

# ================================================================
# CONFIGURATION
# ================================================================

BASE_DIR = r"S:\ECG_Multimodel"

DATA_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "mitbih_processed"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models",
    "mitbih"
)

RESULT_DIR = os.path.join(
    BASE_DIR,
    "results",
    "mitbih"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# Dataset files
X_TRAIN_PATH = os.path.join(DATA_DIR, "X_train.npy")
Y_TRAIN_PATH = os.path.join(DATA_DIR, "y_train.npy")

X_VAL_PATH = os.path.join(DATA_DIR, "X_val.npy")
Y_VAL_PATH = os.path.join(DATA_DIR, "y_val.npy")

X_TEST_PATH = os.path.join(DATA_DIR, "X_test.npy")
Y_TEST_PATH = os.path.join(DATA_DIR, "y_test.npy")

# Classes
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

NUM_CLASSES = 5
INPUT_LENGTH = 300

BATCH_SIZE = 128
EPOCHS = 30
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# ================================================================
# HEADER
# ================================================================

print("=" * 70)
print("MIT-BIH CNN-BiLSTM TRAINING V1")
print("=" * 70)

print("\nBase directory:")
print(BASE_DIR)

print("\nDataset directory:")
print(DATA_DIR)

print("\nModel directory:")
print(MODEL_DIR)

print("\nResults directory:")
print(RESULT_DIR)


# ================================================================
# STEP 1 - FILE VERIFICATION
# ================================================================

print("\n" + "=" * 70)
print("STEP 1 - FILE VERIFICATION")
print("=" * 70)

required_files = [
    X_TRAIN_PATH,
    Y_TRAIN_PATH,
    X_VAL_PATH,
    Y_VAL_PATH,
    X_TEST_PATH,
    Y_TEST_PATH
]

for file_path in required_files:

    if os.path.exists(file_path):

        size_mb = os.path.getsize(file_path) / (1024 * 1024)

        print(
            f"[OK] {os.path.basename(file_path)} "
            f"({size_mb:.2f} MB)"
        )

    else:

        print("[ERROR] Missing:")
        print(file_path)

        raise FileNotFoundError(file_path)


# ================================================================
# STEP 2 - LOAD DATA
# ================================================================

print("\n" + "=" * 70)
print("STEP 2 - LOADING DATA")
print("=" * 70)

print("\nLoading training data...")

X_train = np.load(X_TRAIN_PATH)
y_train = np.load(Y_TRAIN_PATH)

print("Loading validation data...")

X_val = np.load(X_VAL_PATH)
y_val = np.load(Y_VAL_PATH)

print("Loading test data...")

X_test = np.load(X_TEST_PATH)
y_test = np.load(Y_TEST_PATH)

print("\nDataset shapes:")

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_val  :", X_val.shape)
print("y_val  :", y_val.shape)

print("X_test :", X_test.shape)
print("y_test :", y_test.shape)


# ================================================================
# STEP 3 - DATA VALIDATION
# ================================================================

print("\n" + "=" * 70)
print("STEP 3 - DATA VALIDATION")
print("=" * 70)

expected_train = (len(X_train), INPUT_LENGTH)
expected_val = (len(X_val), INPUT_LENGTH)
expected_test = (len(X_test), INPUT_LENGTH)

print("\nExpected training shape:")
print(expected_train)

print("Actual training shape:")
print(X_train.shape)

if X_train.shape[1] == INPUT_LENGTH:
    print("[PASS] Training shape")
else:
    raise ValueError("Training input length is not 300.")

print("\nExpected validation shape:")
print(expected_val)

print("Actual validation shape:")
print(X_val.shape)

if X_val.shape[1] == INPUT_LENGTH:
    print("[PASS] Validation shape")
else:
    raise ValueError("Validation input length is not 300.")

print("\nExpected test shape:")
print(expected_test)

print("Actual test shape:")
print(X_test.shape)

if X_test.shape[1] == INPUT_LENGTH:
    print("[PASS] Test shape")
else:
    raise ValueError("Test input length is not 300.")


# ================================================================
# STEP 4 - NUMERICAL VALIDATION
# ================================================================

print("\n" + "=" * 70)
print("STEP 4 - NUMERICAL VALIDATION")
print("=" * 70)

print("\nChecking NaN values...")

if np.isnan(X_train).any():
    raise ValueError("NaN values detected in X_train")

if np.isnan(X_val).any():
    raise ValueError("NaN values detected in X_val")

if np.isnan(X_test).any():
    raise ValueError("NaN values detected in X_test")

print("[PASS] No NaN values")


print("\nChecking Inf values...")

if np.isinf(X_train).any():
    raise ValueError("Inf values detected in X_train")

if np.isinf(X_val).any():
    raise ValueError("Inf values detected in X_val")

if np.isinf(X_test).any():
    raise ValueError("Inf values detected in X_test")

print("[PASS] No Inf values")


print("\nTraining mean:")
print(float(X_train.mean()))

print("Training standard deviation:")
print(float(X_train.std()))

print("Training minimum:")
print(float(X_train.min()))

print("Training maximum:")
print(float(X_train.max()))


# ================================================================
# STEP 5 - LABEL VALIDATION
# ================================================================

print("\n" + "=" * 70)
print("STEP 5 - LABEL VALIDATION")
print("=" * 70)

all_train_labels = np.unique(y_train)
all_val_labels = np.unique(y_val)
all_test_labels = np.unique(y_test)

print("\nTraining labels:")
print(all_train_labels)

print("Validation labels:")
print(all_val_labels)

print("Test labels:")
print(all_test_labels)

if not np.all((y_train >= 0) & (y_train < NUM_CLASSES)):
    raise ValueError("Invalid training labels")

if not np.all((y_val >= 0) & (y_val < NUM_CLASSES)):
    raise ValueError("Invalid validation labels")

if not np.all((y_test >= 0) & (y_test < NUM_CLASSES)):
    raise ValueError("Invalid test labels")

print("\n[PASS] All labels are within range 0-4")


# ================================================================
# STEP 6 - CLASS DISTRIBUTION
# ================================================================

print("\n" + "=" * 70)
print("STEP 6 - CLASS DISTRIBUTION")
print("=" * 70)

print("\nTRAINING DISTRIBUTION")

train_counts = np.bincount(
    y_train,
    minlength=NUM_CLASSES
)

for i, count in enumerate(train_counts):

    print(
        f"{i} - {CLASS_NAMES[i]:3s} : "
        f"{count:6d} | "
        f"{CLASS_DESCRIPTIONS[CLASS_NAMES[i]]}"
    )


print("\nVALIDATION DISTRIBUTION")

val_counts = np.bincount(
    y_val,
    minlength=NUM_CLASSES
)

for i, count in enumerate(val_counts):

    print(
        f"{i} - {CLASS_NAMES[i]:3s} : "
        f"{count:6d}"
    )


print("\nTEST DISTRIBUTION")

test_counts = np.bincount(
    y_test,
    minlength=NUM_CLASSES
)

for i, count in enumerate(test_counts):

    print(
        f"{i} - {CLASS_NAMES[i]:3s} : "
        f"{count:6d}"
    )


# ================================================================
# STEP 7 - NORMALIZATION
# ================================================================

print("\n" + "=" * 70)
print("STEP 7 - SIGNAL NORMALIZATION")
print("=" * 70)

# The preprocessing pipeline has already produced numerical ECG
# samples. We apply global training-set standardization here.
#
# Important:
#   Mean/std are calculated ONLY from training data.
#   Validation and test data use the same statistics.

train_mean = X_train.mean()
train_std = X_train.std()

if train_std == 0:
    raise ValueError("Training standard deviation is zero.")

print("\nTraining mean:")
print(train_mean)

print("Training std:")
print(train_std)

X_train = (X_train - train_mean) / train_std
X_val = (X_val - train_mean) / train_std
X_test = (X_test - train_mean) / train_std

print("\n[OK] Standardization complete")

print("\nNormalized training mean:")
print(float(X_train.mean()))

print("Normalized training std:")
print(float(X_train.std()))


# ================================================================
# STEP 8 - RESHAPE FOR CNN
# ================================================================

print("\n" + "=" * 70)
print("STEP 8 - PREPARING MODEL INPUT")
print("=" * 70)

# Conv1D expects:
#   (samples, timesteps, channels)

X_train = X_train.astype(np.float32)
X_val = X_val.astype(np.float32)
X_test = X_test.astype(np.float32)

X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]
X_test = X_test[..., np.newaxis]

print("\nFinal X_train:")
print(X_train.shape)

print("Final X_val:")
print(X_val.shape)

print("Final X_test:")
print(X_test.shape)

print("\nExpected model input:")
print("(None, 300, 1)")


# ================================================================
# STEP 9 - CLASS WEIGHTS
# ================================================================

print("\n" + "=" * 70)
print("STEP 9 - CALCULATING CLASS WEIGHTS")
print("=" * 70)

# MIT-BIH is highly imbalanced.
#
# Standard inverse-frequency weights would make the Q class
# excessively dominant because it has only 6 training samples.
#
# Therefore we use a square-root inverse-frequency strategy
# and cap the maximum weight.

max_count = train_counts.max()

class_weights = {}

MAX_WEIGHT = 20.0

for i in range(NUM_CLASSES):

    count = train_counts[i]

    if count > 0:

        weight = np.sqrt(max_count / count)

        weight = min(weight, MAX_WEIGHT)

    else:

        weight = 1.0

    class_weights[i] = float(weight)

print("\nClass weights:")

for i in range(NUM_CLASSES):

    print(
        f"{CLASS_NAMES[i]} : "
        f"{class_weights[i]:.4f}"
    )


# ================================================================
# STEP 10 - BUILD CNN-BiLSTM MODEL
# ================================================================

print("\n" + "=" * 70)
print("STEP 10 - BUILDING CNN-BiLSTM MODEL")
print("=" * 70)


def build_model():

    inputs = layers.Input(
        shape=(INPUT_LENGTH, 1),
        name="ecg_input"
    )

    # ------------------------------------------------------------
    # CNN BLOCK 1
    # ------------------------------------------------------------

    x = layers.Conv1D(
        filters=32,
        kernel_size=7,
        padding="same",
        activation="relu",
        name="conv1"
    )(inputs)

    x = layers.BatchNormalization(
        name="bn1"
    )(x)

    x = layers.MaxPooling1D(
        pool_size=2,
        name="pool1"
    )(x)

    x = layers.Dropout(
        0.15,
        name="dropout1"
    )(x)

    # ------------------------------------------------------------
    # CNN BLOCK 2
    # ------------------------------------------------------------

    x = layers.Conv1D(
        filters=64,
        kernel_size=5,
        padding="same",
        activation="relu",
        name="conv2"
    )(x)

    x = layers.BatchNormalization(
        name="bn2"
    )(x)

    x = layers.MaxPooling1D(
        pool_size=2,
        name="pool2"
    )(x)

    x = layers.Dropout(
        0.20,
        name="dropout2"
    )(x)

    # ------------------------------------------------------------
    # CNN BLOCK 3
    # ------------------------------------------------------------

    x = layers.Conv1D(
        filters=128,
        kernel_size=5,
        padding="same",
        activation="relu",
        name="conv3"
    )(x)

    x = layers.BatchNormalization(
        name="bn3"
    )(x)

    x = layers.MaxPooling1D(
        pool_size=2,
        name="pool3"
    )(x)

    x = layers.Dropout(
        0.20,
        name="dropout3"
    )(x)

    # ------------------------------------------------------------
    # CNN BLOCK 4
    # ------------------------------------------------------------

    x = layers.Conv1D(
        filters=128,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="conv4"
    )(x)

    x = layers.BatchNormalization(
        name="bn4"
    )(x)

    # ------------------------------------------------------------
    # BiLSTM
    # ------------------------------------------------------------

    x = layers.Bidirectional(
        layers.LSTM(
            64,
            return_sequences=True,
            dropout=0.20
        ),
        name="bilstm"
    )(x)

    # ------------------------------------------------------------
    # GLOBAL FEATURE EXTRACTION
    # ------------------------------------------------------------

    x = layers.GlobalAveragePooling1D(
        name="global_average_pooling"
    )(x)

    # ------------------------------------------------------------
    # DENSE CLASSIFIER
    # ------------------------------------------------------------

    x = layers.Dense(
        128,
        activation="relu",
        name="dense128"
    )(x)

    x = layers.BatchNormalization(
        name="dense_bn"
    )(x)

    x = layers.Dropout(
        0.40,
        name="classifier_dropout"
    )(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="output"
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="MITBIH_CNN_BiLSTM"
    )

    return model


model = build_model()


# ================================================================
# STEP 11 - COMPILE MODEL
# ================================================================

print("\n" + "=" * 70)
print("STEP 11 - COMPILING MODEL")
print("=" * 70)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=[
        "accuracy"
    ]
)

model.summary()


# ================================================================
# STEP 12 - CALLBACKS
# ================================================================

print("\n" + "=" * 70)
print("STEP 12 - PREPARING CALLBACKS")
print("=" * 70)

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "mitbih_cnn_bilstm_best_v1.keras"
)

FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "mitbih_cnn_bilstm_final_v1.keras"
)

checkpoint = callbacks.ModelCheckpoint(
    BEST_MODEL_PATH,
    monitor="val_loss",
    save_best_only=True,
    mode="min",
    verbose=1
)

early_stopping = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=7,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)


# ================================================================
# STEP 13 - TRAIN MODEL
# ================================================================

print("\n" + "=" * 70)
print("STEP 13 - STARTING TRAINING")
print("=" * 70)

print("\nBatch size:")
print(BATCH_SIZE)

print("Maximum epochs:")
print(EPOCHS)

print("\nTraining class weights:")
print(class_weights)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ],
    verbose=1
)


# ================================================================
# STEP 14 - SAVE FINAL MODEL
# ================================================================

print("\n" + "=" * 70)
print("STEP 14 - SAVING FINAL MODEL")
print("=" * 70)

model.save(FINAL_MODEL_PATH)

print("\nFinal model saved:")
print(FINAL_MODEL_PATH)

print("\nBest model saved:")
print(BEST_MODEL_PATH)


# ================================================================
# STEP 15 - TRAINING HISTORY
# ================================================================

print("\n" + "=" * 70)
print("STEP 15 - SAVING TRAINING HISTORY")
print("=" * 70)

history_data = {
    key: [
        float(value)
        for value in values
    ]
    for key, values in history.history.items()
}

history_path = os.path.join(
    RESULT_DIR,
    "training_history_v1.json"
)

with open(
    history_path,
    "w"
) as f:

    json.dump(
        history_data,
        f,
        indent=4
    )

print("\nTraining history saved:")
print(history_path)


# ================================================================
# STEP 16 - ACCURACY GRAPH
# ================================================================

print("\n" + "=" * 70)
print("STEP 16 - GENERATING ACCURACY GRAPH")
print("=" * 70)

plt.figure(figsize=(10, 6))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("MIT-BIH CNN-BiLSTM Accuracy")

plt.legend()
plt.grid(True)

accuracy_path = os.path.join(
    RESULT_DIR,
    "accuracy_v1.png"
)

plt.savefig(
    accuracy_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nAccuracy graph saved:")
print(accuracy_path)


# ================================================================
# STEP 17 - LOSS GRAPH
# ================================================================

print("\n" + "=" * 70)
print("STEP 17 - GENERATING LOSS GRAPH")
print("=" * 70)

plt.figure(figsize=(10, 6))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("MIT-BIH CNN-BiLSTM Loss")

plt.legend()
plt.grid(True)

loss_path = os.path.join(
    RESULT_DIR,
    "loss_v1.png"
)

plt.savefig(
    loss_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nLoss graph saved:")
print(loss_path)


# ================================================================
# STEP 18 - TEST PREDICTIONS
# ================================================================

print("\n" + "=" * 70)
print("STEP 18 - GENERATING TEST PREDICTIONS")
print("=" * 70)

print("\nRunning predictions...")

test_probabilities = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
)

test_predictions = np.argmax(
    test_probabilities,
    axis=1
)

print("\nPrediction shape:")
print(test_probabilities.shape)

print("\nPredicted labels shape:")
print(test_predictions.shape)


# ================================================================
# STEP 19 - TEST ACCURACY
# ================================================================

print("\n" + "=" * 70)
print("STEP 19 - TEST ACCURACY")
print("=" * 70)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    test_predictions
)

macro_precision = precision_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    test_predictions,
    average="weighted",
    zero_division=0
)

print(f"\nTest Accuracy       : {test_accuracy:.4f}")
print(f"Test Accuracy (%)   : {test_accuracy * 100:.2f}%")

print(f"Macro Precision     : {macro_precision:.4f}")
print(f"Macro Recall        : {macro_recall:.4f}")
print(f"Macro F1            : {macro_f1:.4f}")
print(f"Weighted F1         : {weighted_f1:.4f}")
print(f"Balanced Accuracy   : {balanced_accuracy:.4f}")


# ================================================================
# STEP 20 - CLASSIFICATION REPORT
# ================================================================

print("\n" + "=" * 70)
print("STEP 20 - CLASSIFICATION REPORT")
print("=" * 70)

report = classification_report(
    y_test,
    test_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=CLASS_NAMES,
    zero_division=0
)

print("\n")
print(report)

report_path = os.path.join(
    RESULT_DIR,
    "classification_report_v1.txt"
)

with open(
    report_path,
    "w"
) as f:

    f.write(report)

print("\nClassification report saved:")
print(report_path)


# ================================================================
# STEP 21 - CONFUSION MATRIX
# ================================================================

print("\n" + "=" * 70)
print("STEP 21 - CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=list(range(NUM_CLASSES))
)

print("\nConfusion matrix:")

print(cm)

plt.figure(figsize=(8, 7))

plt.imshow(cm)

plt.title("MIT-BIH Confusion Matrix")

plt.colorbar()

plt.xticks(
    range(NUM_CLASSES),
    CLASS_NAMES
)

plt.yticks(
    range(NUM_CLASSES),
    CLASS_NAMES
)

plt.xlabel("Predicted")
plt.ylabel("True")

for i in range(NUM_CLASSES):

    for j in range(NUM_CLASSES):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.tight_layout()

cm_path = os.path.join(
    RESULT_DIR,
    "confusion_matrix_v1.png"
)

plt.savefig(
    cm_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nConfusion matrix saved:")
print(cm_path)


# ================================================================
# STEP 22 - PER-CLASS METRICS
# ================================================================

print("\n" + "=" * 70)
print("STEP 22 - PER-CLASS METRICS")
print("=" * 70)

precision_values = precision_score(
    y_test,
    test_predictions,
    labels=list(range(NUM_CLASSES)),
    average=None,
    zero_division=0
)

recall_values = recall_score(
    y_test,
    test_predictions,
    labels=list(range(NUM_CLASSES)),
    average=None,
    zero_division=0
)

f1_values = f1_score(
    y_test,
    test_predictions,
    labels=list(range(NUM_CLASSES)),
    average=None,
    zero_division=0
)

per_class_df = pd.DataFrame({

    "class_id": range(NUM_CLASSES),

    "class_name": CLASS_NAMES,

    "description": [
        CLASS_DESCRIPTIONS[name]
        for name in CLASS_NAMES
    ],

    "support": test_counts,

    "precision": precision_values,

    "recall": recall_values,

    "f1_score": f1_values
})

print("\n")
print(per_class_df.to_string(index=False))

per_class_path = os.path.join(
    RESULT_DIR,
    "per_class_metrics_v1.csv"
)

per_class_df.to_csv(
    per_class_path,
    index=False
)

print("\nPer-class metrics saved:")
print(per_class_path)


# ================================================================
# STEP 23 - ROC-AUC
# ================================================================

print("\n" + "=" * 70)
print("STEP 23 - ROC-AUC")
print("=" * 70)

y_test_bin = label_binarize(
    y_test,
    classes=list(range(NUM_CLASSES))
)

roc_auc_values = {}

for i in range(NUM_CLASSES):

    try:

        if len(np.unique(y_test_bin[:, i])) < 2:

            roc_auc_values[i] = None

            print(
                f"{CLASS_NAMES[i]} : "
                f"Not available"
            )

        else:

            value = roc_auc_score(
                y_test_bin[:, i],
                test_probabilities[:, i]
            )

            roc_auc_values[i] = float(value)

            print(
                f"{CLASS_NAMES[i]} : "
                f"{value:.4f}"
            )

    except Exception as e:

        roc_auc_values[i] = None

        print(
            f"{CLASS_NAMES[i]} : "
            f"Error - {e}"
        )


valid_auc = [
    value
    for value in roc_auc_values.values()
    if value is not None
]

if len(valid_auc) > 0:

    macro_roc_auc = float(
        np.mean(valid_auc)
    )

else:

    macro_roc_auc = None

print("\nMacro ROC-AUC:")

if macro_roc_auc is not None:
    print(f"{macro_roc_auc:.4f}")
else:
    print("Not available")


# ================================================================
# STEP 24 - ROC CURVE
# ================================================================

print("\n" + "=" * 70)
print("STEP 24 - GENERATING ROC CURVE")
print("=" * 70)

plt.figure(figsize=(10, 8))

for i in range(NUM_CLASSES):

    try:

        if len(np.unique(y_test_bin[:, i])) < 2:
            continue

        fpr, tpr, _ = roc_curve(
            y_test_bin[:, i],
            test_probabilities[:, i]
        )

        roc_auc = auc(
            fpr,
            tpr
        )

        plt.plot(
            fpr,
            tpr,
            label=f"{CLASS_NAMES[i]} (AUC={roc_auc:.3f})"
        )

    except Exception:
        continue


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title(
    "MIT-BIH CNN-BiLSTM ROC Curve"
)

plt.legend(
    loc="lower right"
)

plt.grid(True)

roc_path = os.path.join(
    RESULT_DIR,
    "roc_curve_v1.png"
)

plt.savefig(
    roc_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nROC curve saved:")
print(roc_path)


# ================================================================
# STEP 25 - SAVE TEST PREDICTIONS
# ================================================================

print("\n" + "=" * 70)
print("STEP 25 - SAVING TEST PREDICTIONS")
print("=" * 70)

prediction_df = pd.DataFrame({

    "true_label": y_test,

    "true_class": [
        CLASS_NAMES[int(x)]
        for x in y_test
    ],

    "predicted_label": test_predictions,

    "predicted_class": [
        CLASS_NAMES[int(x)]
        for x in test_predictions
    ],

    "confidence": np.max(
        test_probabilities,
        axis=1
    )
})

for i in range(NUM_CLASSES):

    prediction_df[
        f"prob_{CLASS_NAMES[i]}"
    ] = test_probabilities[:, i]


prediction_path = os.path.join(
    RESULT_DIR,
    "test_predictions_v1.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)

print("\nTest predictions saved:")
print(prediction_path)


# ================================================================
# STEP 26 - EVALUATION SUMMARY
# ================================================================

print("\n" + "=" * 70)
print("STEP 26 - SAVING EVALUATION SUMMARY")
print("=" * 70)

summary = {

    "model": "MITBIH_CNN_BiLSTM",

    "input_shape": [
        INPUT_LENGTH,
        1
    ],

    "num_classes": NUM_CLASSES,

    "classes": CLASS_NAMES,

    "class_descriptions": CLASS_DESCRIPTIONS,

    "train_samples": int(len(X_train)),

    "validation_samples": int(len(X_val)),

    "test_samples": int(len(X_test)),

    "batch_size": BATCH_SIZE,

    "maximum_epochs": EPOCHS,

    "epochs_completed": len(
        history.history["loss"]
    ),

    "test_accuracy": float(
        test_accuracy
    ),

    "macro_precision": float(
        macro_precision
    ),

    "macro_recall": float(
        macro_recall
    ),

    "macro_f1": float(
        macro_f1
    ),

    "weighted_f1": float(
        weighted_f1
    ),

    "balanced_accuracy": float(
        balanced_accuracy
    ),

    "macro_roc_auc": macro_roc_auc,

    "roc_auc_per_class": {
        CLASS_NAMES[i]: roc_auc_values[i]
        for i in range(NUM_CLASSES)
    },

    "class_weights": class_weights,

    "best_model": BEST_MODEL_PATH,

    "final_model": FINAL_MODEL_PATH
}


summary_path = os.path.join(
    RESULT_DIR,
    "evaluation_summary_v1.json"
)

with open(
    summary_path,
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )

print("\nEvaluation summary saved:")
print(summary_path)


# ================================================================
# FINAL OUTPUT
# ================================================================

print("\n" + "=" * 70)
print("MIT-BIH CNN-BiLSTM TRAINING V1 COMPLETE")
print("=" * 70)

print(
    f"\nFinal Test Accuracy : "
    f"{test_accuracy * 100:.2f}%"
)

print(
    f"Macro F1            : "
    f"{macro_f1:.4f}"
)

print(
    f"Weighted F1         : "
    f"{weighted_f1:.4f}"
)

print(
    f"Balanced Accuracy   : "
    f"{balanced_accuracy:.4f}"
)

if macro_roc_auc is not None:

    print(
        f"Macro ROC-AUC       : "
        f"{macro_roc_auc:.4f}"
    )

print("\nModels created:")

print(
    BEST_MODEL_PATH
)

print(
    FINAL_MODEL_PATH
)

print("\nResults created:")

print(
    history_path
)

print(
    accuracy_path
)

print(
    loss_path
)

print(
    report_path
)

print(
    cm_path
)

print(
    per_class_path
)

print(
    roc_path
)

print(
    prediction_path
)

print(
    summary_path
)

print("\n" + "=" * 70)
print("V1 FINISHED SUCCESSFULLY")
print("=" * 70)