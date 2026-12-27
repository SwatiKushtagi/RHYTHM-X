# ============================================================
# PTB-XL CNN-BiLSTM TRAINING V2
# ============================================================
#
# Purpose:
#   Train a CNN-BiLSTM model on the preprocessed PTB-XL dataset.
#
# Improvements over V1:
#   1. Dataset normalization is performed once before tf.data.
#   2. No normalize_signal() call inside the generator.
#   3. Uses tf.data.Dataset.from_tensor_slices().
#   4. Uses sample weights for class imbalance.
#   5. Avoids duplicate data-pipeline creation.
#   6. Includes model saving, history, graphs and evaluation.
#
# ============================================================


# ============================================================
# IMPORTS
# ============================================================

import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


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


# Create output directories
MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

INPUT_LENGTH = 5000
NUM_LEADS = 12
NUM_CLASSES = 5

# IMPORTANT:
# Keep this at 3 initially.
# Once the complete pipeline works, we can increase it.
EPOCHS = 20

BATCH_SIZE = 32

LEARNING_RATE = 1e-3


# ============================================================
# CLASS NAMES
# ============================================================

CLASS_NAMES = [
    "NORM",
    "MI",
    "HYP",
    "CD",
    "STTC"
]


# ============================================================
# PRINT HEADER
# ============================================================

print("=" * 70)
print("PTB-XL CNN-BiLSTM TRAINING V2")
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

    if filepath.exists():

        print(
            f"[OK] {filename}"
        )

    else:

        raise FileNotFoundError(
            f"Missing required file: {filepath}"
        )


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


if X_train.shape[1:] != (
    INPUT_LENGTH,
    NUM_LEADS
):

    raise ValueError(
        f"Unexpected X_train shape: {X_train.shape}"
    )


if X_val.shape[1:] != (
    INPUT_LENGTH,
    NUM_LEADS
):

    raise ValueError(
        f"Unexpected X_val shape: {X_val.shape}"
    )


if X_test.shape[1:] != (
    INPUT_LENGTH,
    NUM_LEADS
):

    raise ValueError(
        f"Unexpected X_test shape: {X_test.shape}"
    )


if len(X_train) != len(y_train):

    raise ValueError(
        "Training X/y length mismatch"
    )


if len(X_val) != len(y_val):

    raise ValueError(
        "Validation X/y length mismatch"
    )


if len(X_test) != len(y_test):

    raise ValueError(
        "Test X/y length mismatch"
    )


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
    y_train
)

expected_labels = np.arange(
    NUM_CLASSES
)


print(
    "Labels found:",
    unique_labels
)


if not np.array_equal(
    unique_labels,
    expected_labels
):

    raise ValueError(
        "Expected labels 0-4"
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
# CLASS WEIGHTS
# ============================================================

print()
print("=" * 70)
print("CALCULATING CLASS WEIGHTS")
print("=" * 70)


classes = np.unique(
    y_train
)


weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)


class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(
        classes,
        weights
    )
}


for class_id in classes:

    print(
        f"{class_id} - "
        f"{CLASS_NAMES[class_id]:<5}: "
        f"{class_weights[int(class_id)]:.4f}"
    )


# ============================================================
# NORMALIZE DATASETS
# ============================================================
#
# IMPORTANT:
# Normalization is performed ONCE here.
#
# We do NOT normalize again inside the tf.data pipeline.
#
# Per-lead normalization:
#
#   x_normalized = (x - mean) / std
#
# ============================================================

print()
print("=" * 70)
print("NORMALIZING DATASETS")
print("=" * 70)


def normalize_dataset(X):

    X = X.astype(
        np.float32
    )

    # Mean/std for each ECG lead
    mean = np.mean(
        X,
        axis=(0, 1),
        keepdims=True
    )

    std = np.std(
        X,
        axis=(0, 1),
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


print(
    "Normalizing training data..."
)

X_train = normalize_dataset(
    X_train
)


print(
    "Normalizing validation data..."
)

X_val = normalize_dataset(
    X_val
)


print(
    "Normalizing test data..."
)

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


print(
    "Train mean:",
    float(np.mean(X_train))
)

print(
    "Train std:",
    float(np.std(X_train))
)


if not np.isfinite(
    X_train
).all():

    raise ValueError(
        "X_train contains NaN or Inf"
    )


if not np.isfinite(
    X_val
).all():

    raise ValueError(
        "X_val contains NaN or Inf"
    )


if not np.isfinite(
    X_test
).all():

    raise ValueError(
        "X_test contains NaN or Inf"
    )


print(
    "[PASS] No NaN/Inf values"
)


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


print(
    "[OK] Sample weights created"
)


# ============================================================
# CREATE TF.DATA PIPELINES
# ============================================================

print()
print("=" * 70)
print("CREATING DATA PIPELINES")
print("=" * 70)


# ------------------------------------------------------------
# TRAINING DATASET
# ------------------------------------------------------------

train_ds = tf.data.Dataset.from_tensor_slices(
    (
        X_train,
        y_train,
        train_sample_weights
    )
)


train_ds = train_ds.shuffle(
    buffer_size=len(y_train),
    reshuffle_each_iteration=True
)


train_ds = train_ds.batch(
    BATCH_SIZE,
    drop_remainder=False
)


train_ds = train_ds.prefetch(
    tf.data.AUTOTUNE
)


# ------------------------------------------------------------
# VALIDATION DATASET
# ------------------------------------------------------------

val_ds = tf.data.Dataset.from_tensor_slices(
    (
        X_val,
        y_val,
        val_sample_weights
    )
)


val_ds = val_ds.batch(
    BATCH_SIZE,
    drop_remainder=False
)


val_ds = val_ds.prefetch(
    tf.data.AUTOTUNE
)


# ------------------------------------------------------------
# TEST DATASET
# ------------------------------------------------------------

test_ds = tf.data.Dataset.from_tensor_slices(
    (
        X_test,
        y_test,
        test_sample_weights
    )
)


test_ds = test_ds.batch(
    BATCH_SIZE,
    drop_remainder=False
)


test_ds = test_ds.prefetch(
    tf.data.AUTOTUNE
)


print(
    "[OK] Training pipeline"
)

print(
    "[OK] Validation pipeline"
)

print(
    "[OK] Test pipeline"
)


# ============================================================
# PIPELINE TEST
# ============================================================

print()
print("=" * 70)
print("TESTING DATA PIPELINE")
print("=" * 70)


sample_batch = next(
    iter(train_ds)
)


sample_X = sample_batch[0]
sample_y = sample_batch[1]
sample_w = sample_batch[2]


print(
    "Batch ECG shape:",
    sample_X.shape
)

print(
    "Batch labels shape:",
    sample_y.shape
)

print(
    "Batch weights shape:",
    sample_w.shape
)


expected_batch_shape = (
    BATCH_SIZE,
    INPUT_LENGTH,
    NUM_LEADS
)


if sample_X.shape != expected_batch_shape:

    raise ValueError(
        f"Unexpected batch shape: "
        f"{sample_X.shape}"
    )


print(
    "[PASS] Data pipeline test"
)


# ============================================================
# BUILD CNN-BiLSTM MODEL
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
        dropout=0.2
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


x = tf.keras.layers.Dropout(
    0.4,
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
# COMPILE MODEL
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


# ============================================================
# MODEL SUMMARY
# ============================================================

model.summary()


# ============================================================
# CALLBACK PATHS
# ============================================================

print()
print("=" * 70)
print("CONFIGURING CALLBACKS")
print("=" * 70)


best_model_path = (
    MODEL_DIR /
    "ptbxl_cnn_bilstm_best_v2.keras"
)


final_model_path = (
    MODEL_DIR /
    "ptbxl_cnn_bilstm_final_v2.keras"
)


# ============================================================
# MODEL CHECKPOINT
# ============================================================

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=str(
        best_model_path
    ),
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
    verbose=1
)


# ============================================================
# EARLY STOPPING
# ============================================================

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=7,
    restore_best_weights=True,
    verbose=1
)


# ============================================================
# REDUCE LEARNING RATE
# ============================================================

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)


# ============================================================
# CSV LOGGER
# ============================================================

csv_logger = tf.keras.callbacks.CSVLogger(
    str(
        RESULT_DIR /
        "training_log_v2.csv"
    ),
    append=False
)


# ============================================================
# TRAINING INFORMATION
# ============================================================

print()
print("=" * 70)
print("STARTING PTB-XL TRAINING")
print("=" * 70)


steps_per_epoch = int(
    np.ceil(
        len(y_train) /
        BATCH_SIZE
    )
)


validation_steps = int(
    np.ceil(
        len(y_val) /
        BATCH_SIZE
    )
)


print()
print(
    "Batch size:",
    BATCH_SIZE
)

print(
    "Epochs:",
    EPOCHS
)

print(
    "Steps per epoch:",
    steps_per_epoch
)

print(
    "Validation steps:",
    validation_steps
)


# ============================================================
# TRAIN MODEL
# ============================================================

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
    final_model_path
)


print()
print("Final model saved:")
print(final_model_path)


print()
print("Best model saved:")
print(best_model_path)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_path = (
    RESULT_DIR /
    "training_history_v2.json"
)


with open(
    history_path,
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
print(history_path)


# ============================================================
# PLOT TRAINING ACCURACY
# ============================================================

print()
print("=" * 70)
print("SAVING TRAINING GRAPHS")
print("=" * 70)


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


plt.title(
    "PTB-XL CNN-BiLSTM Accuracy"
)


plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "Accuracy"
)


plt.legend()


plt.grid(
    True
)


accuracy_path = (
    RESULT_DIR /
    "accuracy_v2.png"
)


plt.savefig(
    accuracy_path,
    dpi=300,
    bbox_inches="tight"
)


plt.close()


print(
    "Accuracy graph saved:"
)

print(
    accuracy_path
)


# ============================================================
# PLOT TRAINING LOSS
# ============================================================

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


plt.title(
    "PTB-XL CNN-BiLSTM Loss"
)


plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "Loss"
)


plt.legend()


plt.grid(
    True
)


loss_path = (
    RESULT_DIR /
    "loss_v2.png"
)


plt.savefig(
    loss_path,
    dpi=300,
    bbox_inches="tight"
)


plt.close()


print(
    "Loss graph saved:"
)

print(
    loss_path
)


# ============================================================
# TEST EVALUATION
# ============================================================

print()
print("=" * 70)
print("EVALUATING ON TEST DATA")
print("=" * 70)


test_results = model.evaluate(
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
    f"Test Loss: {test_loss:.4f}"
)


print(
    f"Test Accuracy: "
    f"{test_accuracy:.4f}"
)


print(
    f"Test Accuracy (%): "
    f"{test_accuracy * 100:.2f}%"
)


# ============================================================
# TEST PREDICTIONS
# ============================================================

print()
print("=" * 70)
print("GENERATING TEST PREDICTIONS")
print("=" * 70)


y_probability = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
)


y_prediction = np.argmax(
    y_probability,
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
    y_prediction,
    labels=np.arange(NUM_CLASSES),
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)


print(
    report
)


report_path = (
    RESULT_DIR /
    "classification_report_v2.txt"
)


with open(
    report_path,
    "w"
) as f:

    f.write(
        report
    )


print()
print(
    "Classification report saved:"
)

print(
    report_path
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
    y_prediction,
    labels=np.arange(NUM_CLASSES)
)


print(
    cm
)


cm_path = (
    RESULT_DIR /
    "confusion_matrix_v2.png"
)


disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)


fig, ax = plt.subplots(
    figsize=(8, 8)
)


disp.plot(
    ax=ax,
    values_format="d"
)


plt.title(
    "PTB-XL CNN-BiLSTM Confusion Matrix"
)


plt.tight_layout()


plt.savefig(
    cm_path,
    dpi=300,
    bbox_inches="tight"
)


plt.close()


print()
print(
    "Confusion matrix saved:"
)

print(
    cm_path
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame(
    {
        "true_label": y_test,
        "predicted_label": y_prediction,
        "true_class": [
            CLASS_NAMES[int(x)]
            for x in y_test
        ],
        "predicted_class": [
            CLASS_NAMES[int(x)]
            for x in y_prediction
        ]
    }
)


prediction_path = (
    RESULT_DIR /
    "test_predictions_v2.csv"
)


prediction_df.to_csv(
    prediction_path,
    index=False
)


print()
print(
    "Test predictions saved:"
)

print(
    prediction_path
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("PTB-XL CNN-BiLSTM TRAINING V2 COMPLETE")
print("=" * 70)


print()
print(
    f"Final Test Accuracy: "
    f"{test_accuracy * 100:.2f}%"
)


print()
print("Files created:")

print(
    best_model_path
)

print(
    final_model_path
)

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
    prediction_path
)

print()
print("=" * 70)