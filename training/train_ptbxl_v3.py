
# ============================================================
# PTB-XL CNN-BiLSTM TRAINING V3
# ============================================================
#
# V3 improvements over V2:
# 1. Proper dataset shuffling
# 2. Moderated class weights
# 3. Lower learning rate
# 4. Stronger regularization
# 5. Early stopping
# 6. ReduceLROnPlateau
# 7. Saves separate V3 results
# 8. Test evaluation
# 9. Classification report
# 10. Confusion matrix
#
# ============================================================

import os
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"S:\ECG_Multimodel")

DATASET_DIR = (
    BASE_DIR /
    "datasets" /
    "ptbxl_processed"
)

MODEL_DIR = (
    BASE_DIR /
    "models"
)

RESULT_DIR = (
    BASE_DIR /
    "results" /
    "ptbxl"
)


MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# MODEL PARAMETERS
# ============================================================

INPUT_LENGTH = 5000
NUM_LEADS = 12
NUM_CLASSES = 5

CLASS_NAMES = [
    "NORM",
    "MI",
    "HYP",
    "CD",
    "STTC"
]

BATCH_SIZE = 32

# V3 uses 20 maximum epochs.
EPOCHS = 20

# Lower learning rate than V2.
LEARNING_RATE = 0.0005


# ============================================================
# OUTPUT FILES
# ============================================================

BEST_MODEL_PATH = (
    MODEL_DIR /
    "ptbxl_cnn_bilstm_best_v3.keras"
)

FINAL_MODEL_PATH = (
    MODEL_DIR /
    "ptbxl_cnn_bilstm_final_v3.keras"
)

HISTORY_PATH = (
    RESULT_DIR /
    "training_history_v3.json"
)

ACCURACY_GRAPH = (
    RESULT_DIR /
    "accuracy_v3.png"
)

LOSS_GRAPH = (
    RESULT_DIR /
    "loss_v3.png"
)

REPORT_PATH = (
    RESULT_DIR /
    "classification_report_v3.txt"
)

CONFUSION_MATRIX_PATH = (
    RESULT_DIR /
    "confusion_matrix_v3.png"
)

PREDICTIONS_PATH = (
    RESULT_DIR /
    "test_predictions_v3.csv"
)

CSV_LOG_PATH = (
    RESULT_DIR /
    "training_log_v3.csv"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("PTB-XL CNN-BiLSTM TRAINING V3")
print("=" * 70)

print()
print("Dataset directory:")
print(DATASET_DIR)

print()
print("Model directory:")
print(MODEL_DIR)

print()
print("Results directory:")
print(RESULT_DIR)


# ============================================================
# DATASET VERIFICATION
# ============================================================

print()
print("=" * 70)
print("DATASET VERIFICATION")
print("=" * 70)

required_files = [
    "X_train.npy",
    "y_train.npy",
    "X_val.npy",
    "y_val.npy",
    "X_test.npy",
    "y_test.npy",
    "class_mapping.csv"
]

for filename in required_files:

    filepath = DATASET_DIR / filename

    if not filepath.exists():

        raise FileNotFoundError(
            f"Missing required file: {filepath}"
        )

    print(f"[OK] {filename}")


# ============================================================
# LOAD DATASET
# ============================================================

print()
print("=" * 70)
print("LOADING DATASET")
print("=" * 70)

X_train = np.load(
    DATASET_DIR / "X_train.npy"
)

y_train = np.load(
    DATASET_DIR / "y_train.npy"
)

X_val = np.load(
    DATASET_DIR / "X_val.npy"
)

y_val = np.load(
    DATASET_DIR / "y_val.npy"
)

X_test = np.load(
    DATASET_DIR / "X_test.npy"
)

y_test = np.load(
    DATASET_DIR / "y_test.npy"
)


print()
print("Train X:", X_train.shape)
print("Train y:", y_train.shape)

print("Val X:  ", X_val.shape)
print("Val y:  ", y_val.shape)

print("Test X: ", X_test.shape)
print("Test y: ", y_test.shape)


# ============================================================
# SHAPE VALIDATION
# ============================================================

print()
print("=" * 70)
print("SHAPE VALIDATION")
print("=" * 70)

assert X_train.shape[1:] == (
    INPUT_LENGTH,
    NUM_LEADS
)

assert X_val.shape[1:] == (
    INPUT_LENGTH,
    NUM_LEADS
)

assert X_test.shape[1:] == (
    INPUT_LENGTH,
    NUM_LEADS
)

assert len(X_train) == len(y_train)
assert len(X_val) == len(y_val)
assert len(X_test) == len(y_test)

print("[PASS] Input shapes")
print("[PASS] Label lengths")


# ============================================================
# LABEL VALIDATION
# ============================================================

print()
print("=" * 70)
print("LABEL VALIDATION")
print("=" * 70)

unique_labels = np.unique(
    np.concatenate(
        [
            y_train,
            y_val,
            y_test
        ]
    )
)

print(
    "Labels found:",
    unique_labels
)

expected_labels = np.arange(
    NUM_CLASSES
)

assert np.array_equal(
    unique_labels,
    expected_labels
)

print("[PASS] Labels 0-4 found")


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print()
print("=" * 70)
print("TRAINING CLASS DISTRIBUTION")
print("=" * 70)

for class_id, class_name in enumerate(
    CLASS_NAMES
):

    count = int(
        np.sum(
            y_train == class_id
        )
    )

    print(
        f"{class_id} - "
        f"{class_name:<5}: "
        f"{count}"
    )


# ============================================================
# MODERATED CLASS WEIGHTS
# ============================================================
#
# V2 used:
#
# NORM = 0.3578
# MI   = 1.2684
# HYP  = 6.2443
# CD   = 1.9153
# STTC = 1.3617
#
# HYP was therefore heavily emphasized.
# This improved HYP recall but caused very poor HYP precision.
#
# V3 uses manually moderated weights.
#
# ============================================================

print()
print("=" * 70)
print("V3 MODERATED CLASS WEIGHTS")
print("=" * 70)

class_weights = {
    0: 0.50,   # NORM
    1: 1.25,   # MI
    2: 2.50,   # HYP
    3: 1.50,   # CD
    4: 1.25    # STTC
}

for class_id in range(NUM_CLASSES):

    print(
        f"{class_id} - "
        f"{CLASS_NAMES[class_id]:<5}: "
        f"{class_weights[class_id]:.4f}"
    )


# ============================================================
# DATA NORMALIZATION
# ============================================================

print()
print("=" * 70)
print("NORMALIZING DATASETS")
print("=" * 70)


def normalize_dataset(X):

    X = X.astype(
        np.float32,
        copy=False
    )

    mean = np.mean(
        X,
        axis=1,
        keepdims=True
    )

    std = np.std(
        X,
        axis=1,
        keepdims=True
    )

    std = np.maximum(
        std,
        1e-6
    )

    X = (
        X - mean
    ) / std

    return X


print("Normalizing training data...")

X_train = normalize_dataset(
    X_train
)

print("Normalizing validation data...")

X_val = normalize_dataset(
    X_val
)

print("Normalizing test data...")

X_test = normalize_dataset(
    X_test
)

print(
    "[OK] Dataset normalization complete"
)


# ============================================================
# NUMERICAL VALIDATION
# ============================================================

print()
print("=" * 70)
print("NUMERICAL VALIDATION")
print("=" * 70)

train_mean = float(
    np.mean(X_train)
)

train_std = float(
    np.std(X_train)
)

print(
    "Train mean:",
    train_mean
)

print(
    "Train std:",
    train_std
)

if (
    not np.isfinite(X_train).all()
    or
    not np.isfinite(X_val).all()
    or
    not np.isfinite(X_test).all()
):

    raise ValueError(
        "NaN or Inf values detected"
    )

print("[PASS] No NaN/Inf values")


# ============================================================
# CREATE SAMPLE WEIGHTS
# ============================================================

print()
print("=" * 70)
print("CREATING SAMPLE WEIGHTS")
print("=" * 70)

train_sample_weights = np.array(
    [
        class_weights[int(label)]
        for label in y_train
    ],
    dtype=np.float32
)

val_sample_weights = np.array(
    [
        class_weights[int(label)]
        for label in y_val
    ],
    dtype=np.float32
)

test_sample_weights = np.array(
    [
        class_weights[int(label)]
        for label in y_test
    ],
    dtype=np.float32
)

print("[OK] Sample weights created")


# ============================================================
# DATA PIPELINES
# ============================================================

print()
print("=" * 70)
print("CREATING DATA PIPELINES")
print("=" * 70)


def make_dataset(
    X,
    y,
    sample_weights,
    training=False
):

    dataset = tf.data.Dataset.from_tensor_slices(
        (
            X,
            y,
            sample_weights
        )
    )

    if training:

        dataset = dataset.shuffle(
            buffer_size=len(y),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.batch(
        BATCH_SIZE,
        drop_remainder=False
    )

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


train_ds = make_dataset(
    X_train,
    y_train,
    train_sample_weights,
    training=True
)

val_ds = make_dataset(
    X_val,
    y_val,
    val_sample_weights,
    training=False
)

test_ds = make_dataset(
    X_test,
    y_test,
    test_sample_weights,
    training=False
)

print("[OK] Training pipeline")
print("[OK] Validation pipeline")
print("[OK] Test pipeline")


# ============================================================
# TEST DATA PIPELINE
# ============================================================

print()
print("=" * 70)
print("TESTING DATA PIPELINE")
print("=" * 70)

sample_batch = next(
    iter(train_ds)
)

batch_ecg = sample_batch[0]
batch_labels = sample_batch[1]
batch_weights = sample_batch[2]

print(
    "Batch ECG shape:",
    batch_ecg.shape
)

print(
    "Batch labels shape:",
    batch_labels.shape
)

print(
    "Batch weights shape:",
    batch_weights.shape
)

print("[PASS] Data pipeline test")


# ============================================================
# BUILD MODEL
# ============================================================

print()
print("=" * 70)
print("BUILDING CNN-BiLSTM MODEL")
print("=" * 70)


inputs = tf.keras.Input(
    shape=(
        INPUT_LENGTH,
        NUM_LEADS
    ),
    name="ecg_input"
)


# ============================================================
# CNN BLOCK 1
# ============================================================

x = tf.keras.layers.Conv1D(
    filters=32,
    kernel_size=7,
    padding="same",
    activation="relu",
    name="conv1"
)(inputs)

x = tf.keras.layers.BatchNormalization(
    name="bn1"
)(x)

x = tf.keras.layers.MaxPooling1D(
    pool_size=2,
    name="pool1"
)(x)

x = tf.keras.layers.Dropout(
    0.10,
    name="dropout_cnn1"
)(x)


# ============================================================
# CNN BLOCK 2
# ============================================================

x = tf.keras.layers.Conv1D(
    filters=64,
    kernel_size=5,
    padding="same",
    activation="relu",
    name="conv2"
)(x)

x = tf.keras.layers.BatchNormalization(
    name="bn2"
)(x)

x = tf.keras.layers.MaxPooling1D(
    pool_size=2,
    name="pool2"
)(x)

x = tf.keras.layers.Dropout(
    0.10,
    name="dropout_cnn2"
)(x)


# ============================================================
# CNN BLOCK 3
# ============================================================

x = tf.keras.layers.Conv1D(
    filters=128,
    kernel_size=5,
    padding="same",
    activation="relu",
    name="conv3"
)(x)

x = tf.keras.layers.BatchNormalization(
    name="bn3"
)(x)

x = tf.keras.layers.MaxPooling1D(
    pool_size=2,
    name="pool3"
)(x)

x = tf.keras.layers.Dropout(
    0.15,
    name="dropout_cnn3"
)(x)


# ============================================================
# CNN BLOCK 4
# ============================================================

x = tf.keras.layers.Conv1D(
    filters=128,
    kernel_size=3,
    padding="same",
    activation="relu",
    name="conv4"
)(x)

x = tf.keras.layers.BatchNormalization(
    name="bn4"
)(x)

x = tf.keras.layers.MaxPooling1D(
    pool_size=2,
    name="pool4"
)(x)


# ============================================================
# BiLSTM
# ============================================================

x = tf.keras.layers.Bidirectional(
    tf.keras.layers.LSTM(
        64,
        return_sequences=True,
        dropout=0.25
    ),
    name="bilstm"
)(x)


# ============================================================
# GLOBAL AVERAGE POOLING
# ============================================================

x = tf.keras.layers.GlobalAveragePooling1D(
    name="global_average_pooling"
)(x)


# ============================================================
# DENSE
# ============================================================

x = tf.keras.layers.Dense(
    128,
    activation="relu",
    name="dense1"
)(x)

x = tf.keras.layers.BatchNormalization(
    name="dense_bn"
)(x)

x = tf.keras.layers.Dropout(
    0.50,
    name="dropout"
)(x)


# ============================================================
# OUTPUT
# ============================================================

outputs = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation="softmax",
    name="prediction"
)(x)


# ============================================================
# CREATE MODEL
# ============================================================

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="PTBXL_CNN_BiLSTM"
)


# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=[
        "accuracy"
    ]
)


model.summary()


# ============================================================
# CALLBACKS
# ============================================================

print()
print("=" * 70)
print("CONFIGURING CALLBACKS")
print("=" * 70)


checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=str(
        BEST_MODEL_PATH
    ),
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
    verbose=1
)


early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=6,
    mode="min",
    restore_best_weights=True,
    verbose=1
)


reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    mode="min",
    min_lr=1e-6,
    verbose=1
)


csv_logger = tf.keras.callbacks.CSVLogger(
    str(
        CSV_LOG_PATH
    ),
    append=False
)


# ============================================================
# TRAINING
# ============================================================

print()
print("=" * 70)
print("STARTING PTB-XL TRAINING V3")
print("=" * 70)

print()
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print("Learning rate:", LEARNING_RATE)
print(
    "Training samples:",
    len(y_train)
)

print(
    "Validation samples:",
    len(y_val)
)

print(
    "Test samples:",
    len(y_test)
)


history = model.fit(
    train_ds,
    epochs=EPOCHS,
    validation_data=val_ds,
    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr,
        csv_logger
    ],
    verbose=1
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

print()
print("=" * 70)
print("SAVING MODELS")
print("=" * 70)

model.save(
    FINAL_MODEL_PATH
)

print()
print("Final model saved:")
print(FINAL_MODEL_PATH)

print()
print("Best model saved:")
print(BEST_MODEL_PATH)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

with open(
    HISTORY_PATH,
    "w"
) as f:

    json.dump(
        {
            key: [
                float(value)
                for value in values
            ]
            for key, values
            in history.history.items()
        },
        f,
        indent=2
    )


print()
print("Training history saved:")
print(HISTORY_PATH)


# ============================================================
# TRAINING GRAPHS
# ============================================================

print()
print("=" * 70)
print("SAVING TRAINING GRAPHS")
print("=" * 70)


# ------------------------------------------------------------
# ACCURACY
# ------------------------------------------------------------

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Accuracy"
)

plt.title(
    "PTB-XL CNN-BiLSTM V3 Accuracy"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    ACCURACY_GRAPH,
    dpi=300
)

plt.close()


print(
    "Accuracy graph saved:"
)

print(
    ACCURACY_GRAPH
)


# ------------------------------------------------------------
# LOSS
# ------------------------------------------------------------

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Loss"
)

plt.title(
    "PTB-XL CNN-BiLSTM V3 Loss"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    LOSS_GRAPH,
    dpi=300
)

plt.close()


print(
    "Loss graph saved:"
)

print(
    LOSS_GRAPH
)


# ============================================================
# LOAD BEST MODEL
# ============================================================

print()
print("=" * 70)
print("LOADING BEST MODEL FOR TESTING")
print("=" * 70)

best_model = tf.keras.models.load_model(
    BEST_MODEL_PATH
)

print(
    "[OK] Best model loaded"
)


# ============================================================
# TEST EVALUATION
# ============================================================

print()
print("=" * 70)
print("EVALUATING ON TEST DATA")
print("=" * 70)

test_results = best_model.evaluate(
    test_ds,
    verbose=1
)

test_loss = float(
    test_results[0]
)

test_accuracy = float(
    test_results[1]
)

print()
print(
    "Test Loss:",
    f"{test_loss:.4f}"
)

print(
    "Test Accuracy:",
    f"{test_accuracy:.4f}"
)

print(
    "Test Accuracy (%):",
    f"{test_accuracy * 100:.2f}%"
)


# ============================================================
# GENERATE TEST PREDICTIONS
# ============================================================

print()
print("=" * 70)
print("GENERATING TEST PREDICTIONS")
print("=" * 70)


predicted_probabilities = (
    best_model.predict(
        test_ds,
        verbose=1
    )
)


predicted_labels = np.argmax(
    predicted_probabilities,
    axis=1
)


print(
    "[OK] Predictions generated"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print()
print("=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)


report = classification_report(
    y_test,
    predicted_labels,
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)


print(
    report
)


with open(
    REPORT_PATH,
    "w"
) as f:

    f.write(
        "PTB-XL CNN-BiLSTM V3\n"
    )

    f.write(
        "=" * 70
    )

    f.write(
        "\n\n"
    )

    f.write(
        f"Test Accuracy: "
        f"{test_accuracy * 100:.2f}%\n\n"
    )

    f.write(
        report
    )


print()
print(
    "Classification report saved:"
)

print(
    REPORT_PATH
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print()
print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)


cm = confusion_matrix(
    y_test,
    predicted_labels
)


print(
    cm
)


plt.figure(
    figsize=(8, 7)
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)

disp.plot(
    values_format="d"
)

plt.title(
    "PTB-XL CNN-BiLSTM V3 Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    CONFUSION_MATRIX_PATH,
    dpi=300
)

plt.close()


print()
print(
    "Confusion matrix saved:"
)

print(
    CONFUSION_MATRIX_PATH
)


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame(
    {
        "actual_label": y_test,
        "actual_class": [
            CLASS_NAMES[int(x)]
            for x in y_test
        ],
        "predicted_label": predicted_labels,
        "predicted_class": [
            CLASS_NAMES[int(x)]
            for x in predicted_labels
        ],
        "confidence": np.max(
            predicted_probabilities,
            axis=1
        )
    }
)


for class_id, class_name in enumerate(
    CLASS_NAMES
):

    prediction_df[
        f"prob_{class_name}"
    ] = predicted_probabilities[
        :,
        class_id
    ]


prediction_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)


print()
print(
    "Test predictions saved:"
)

print(
    PREDICTIONS_PATH
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("PTB-XL CNN-BiLSTM TRAINING V3 COMPLETE")
print("=" * 70)

print()
print(
    "Final Test Accuracy:",
    f"{test_accuracy * 100:.2f}%"
)

print()
print("Files created:")

print(
    BEST_MODEL_PATH
)

print(
    FINAL_MODEL_PATH
)

print(
    HISTORY_PATH
)

print(
    ACCURACY_GRAPH
)

print(
    LOSS_GRAPH
)

print(
    REPORT_PATH
)

print(
    CONFUSION_MATRIX_PATH
)

print(
    PREDICTIONS_PATH
)

print(
    CSV_LOG_PATH
)

print()
print("=" * 70)

