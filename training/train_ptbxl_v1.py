import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize

import matplotlib.pyplot as plt


# ============================================================
# PTB-XL CNN-BiLSTM TRAINING V1
# ============================================================

print("=" * 70)
print("PTB-XL CNN-BiLSTM TRAINING V1")
print("=" * 70)

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

BASE_DIR = Path("S:/ECG_Multimodel")

DATA_DIR = BASE_DIR / "datasets" / "ptbxl_processed"

MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results" / "ptbxl"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

NUM_CLASSES = 5
INPUT_LENGTH = 5000
NUM_LEADS = 12

BATCH_SIZE = 32
EPOCHS = 30
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

CLASS_NAMES = [
    "NORM",
    "MI",
    "HYP",
    "CD",
    "STTC"
]

print()
print("Dataset directory:")
print(DATA_DIR)

print()
print("Model directory:")
print(MODEL_DIR)

print()
print("Results directory:")
print(RESULT_DIR)


# ============================================================
# VERIFY DATASET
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

    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    print(f"[OK] {filename}")


# ============================================================
# LOAD USING MEMORY MAP
# ============================================================

print()
print("=" * 70)
print("LOADING DATASET")
print("=" * 70)

X_train = np.load(
    DATA_DIR / "X_train.npy",
    mmap_mode="r"
)

y_train = np.load(
    DATA_DIR / "y_train.npy"
)

X_val = np.load(
    DATA_DIR / "X_val.npy",
    mmap_mode="r"
)

y_val = np.load(
    DATA_DIR / "y_val.npy"
)

X_test = np.load(
    DATA_DIR / "X_test.npy",
    mmap_mode="r"
)

y_test = np.load(
    DATA_DIR / "y_test.npy"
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

assert X_train.shape[1:] == (INPUT_LENGTH, NUM_LEADS)
assert X_val.shape[1:] == (INPUT_LENGTH, NUM_LEADS)
assert X_test.shape[1:] == (INPUT_LENGTH, NUM_LEADS)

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
    np.concatenate([
        y_train,
        y_val,
        y_test
    ])
)

print("Labels found:", unique_labels)

expected_labels = np.arange(NUM_CLASSES)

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

for class_id, class_name in enumerate(CLASS_NAMES):

    count = int(
        np.sum(y_train == class_id)
    )

    print(
        f"{class_id} - {class_name:<5}: {count}"
    )


# ============================================================
# CLASS WEIGHTS
# ============================================================

print()
print("=" * 70)
print("CALCULATING CLASS WEIGHTS")
print("=" * 70)

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(classes, weights)
}

for class_id in classes:

    print(
        f"{class_id} - "
        f"{CLASS_NAMES[class_id]:<5}: "
        f"{class_weights[int(class_id)]:.4f}"
    )


# ============================================================
# DATA NORMALIZATION
# ============================================================

def normalize_signal(x):

    x = tf.cast(x, tf.float32)

    # Per-lead normalization
    mean = tf.reduce_mean(
        x,
        axis=0,
        keepdims=True
    )

    std = tf.math.reduce_std(
        x,
        axis=0,
        keepdims=True
    )

    std = tf.maximum(std, 1e-6)

    x = (x - mean) / std

    return x


# ============================================================
# TF.DATA GENERATOR
# ============================================================

def make_dataset(X, y, training=False):

    def generator():

        indices = np.arange(len(y))

        if training:
            np.random.shuffle(indices)

        for idx in indices:

            signal = np.asarray(
                X[idx],
                dtype=np.float32
            )

            label = int(y[idx])

            signal = normalize_signal(signal)

            weight = np.float32(
                class_weights[label]
            )

            yield signal, label, weight

    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(
                shape=(INPUT_LENGTH, NUM_LEADS),
                dtype=tf.float32
            ),
            tf.TensorSpec(
                shape=(),
                dtype=tf.int32
            ),
            tf.TensorSpec(
                shape=(),
                dtype=tf.float32
            )
        )
    )

    if training:
        dataset = dataset.repeat()

    dataset = dataset.batch(
        BATCH_SIZE,
        drop_remainder=False
    )

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


print()
print("=" * 70)
print("CREATING DATA PIPELINES")
print("=" * 70)

train_ds = make_dataset(
    X_train,
    y_train,
    training=True
)

val_ds = make_dataset(
    X_val,
    y_val,
    training=False
)

test_ds = make_dataset(
    X_test,
    y_test,
    training=False
)

print("[OK] Training pipeline")
print("[OK] Validation pipeline")
print("[OK] Test pipeline")


# ============================================================
# BUILD MODEL
# ============================================================

print()
print("=" * 70)
print("BUILDING CNN-BiLSTM MODEL")
print("=" * 70)


inputs = tf.keras.Input(
    shape=(INPUT_LENGTH, NUM_LEADS),
    name="ecg_input"
)


# ------------------------------------------------------------
# CNN BLOCK 1
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# CNN BLOCK 2
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# CNN BLOCK 3
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# CNN BLOCK 4
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# BiLSTM
# ------------------------------------------------------------

x = tf.keras.layers.Bidirectional(
    tf.keras.layers.LSTM(
        64,
        return_sequences=True,
        dropout=0.2
    ),
    name="bilstm"
)(x)


# ------------------------------------------------------------
# GLOBAL POOLING
# ------------------------------------------------------------

x = tf.keras.layers.GlobalAveragePooling1D(
    name="global_average_pooling"
)(x)


# ------------------------------------------------------------
# DENSE
# ------------------------------------------------------------

x = tf.keras.layers.Dense(
    128,
    activation="relu",
    name="dense1"
)(x)

x = tf.keras.layers.Dropout(
    0.4,
    name="dropout"
)(x)


# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

outputs = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation="softmax",
    name="prediction"
)(x)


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
        learning_rate=1e-3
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

best_model_path = (
    MODEL_DIR /
    "ptbxl_cnn_bilstm_best.keras"
)

final_model_path = (
    MODEL_DIR /
    "ptbxl_cnn_bilstm_final.keras"
)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=str(best_model_path),
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
    verbose=1
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=7,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)

csv_logger = tf.keras.callbacks.CSVLogger(
    str(RESULT_DIR / "training_log.csv"),
    append=False
)


# ============================================================
# TRAINING
# ============================================================

print()
print("=" * 70)
print("STARTING PTB-XL TRAINING")
print("=" * 70)

steps_per_epoch = int(
    np.ceil(len(y_train) / BATCH_SIZE)
)

validation_steps = int(
    np.ceil(len(y_val) / BATCH_SIZE)
)

print()
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print("Steps per epoch:", steps_per_epoch)
print("Validation steps:", validation_steps)


history = model.fit(
    train_ds,
    epochs=EPOCHS,
    steps_per_epoch=steps_per_epoch,
    validation_data=val_ds,
    validation_steps=validation_steps,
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
# SAVE HISTORY
# ============================================================

history_path = (
    RESULT_DIR /
    "training_history.json"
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
# PLOT TRAINING HISTORY
# ============================================================

print()
print("=" * 70)
print("SAVING TRAINING GRAPHS")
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
plt.title("PTB-XL CNN-BiLSTM Accuracy")
plt.legend()
plt.grid(True)

plt.savefig(
    RESULT_DIR / "accuracy_curve.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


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
plt.title("PTB-XL CNN-BiLSTM Loss")
plt.legend()
plt.grid(True)

plt.savefig(
    RESULT_DIR / "loss_curve.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# LOAD BEST MODEL
# ============================================================

print()
print("=" * 70)
print("LOADING BEST MODEL")
print("=" * 70)

best_model = tf.keras.models.load_model(
    best_model_path
)

print("[OK] Best model loaded")


# ============================================================
# TEST PREDICTIONS
# ============================================================

print()
print("=" * 70)
print("RUNNING TEST EVALUATION")
print("=" * 70)

test_steps = int(
    np.ceil(len(y_test) / BATCH_SIZE)
)

test_loss, test_accuracy = best_model.evaluate(
    test_ds,
    steps=test_steps,
    verbose=1
)

print()
print(f"Test Loss:     {test_loss:.6f}")
print(f"Test Accuracy: {test_accuracy:.6f}")


# ============================================================
# GENERATE TEST PROBABILITIES
# ============================================================

print()
print("Generating test predictions...")

probabilities = best_model.predict(
    test_ds,
    steps=test_steps,
    verbose=1
)

probabilities = probabilities[
    :len(y_test)
]

predictions = np.argmax(
    probabilities,
    axis=1
)

print(
    "Prediction shape:",
    probabilities.shape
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
    predictions,
    labels=np.arange(NUM_CLASSES),
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)

print(report)

with open(
    RESULT_DIR / "classification_report.txt",
    "w"
) as f:

    f.write(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print()
print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=np.arange(NUM_CLASSES)
)

print(cm)

np.savetxt(
    RESULT_DIR / "confusion_matrix.csv",
    cm,
    delimiter=",",
    fmt="%d"
)


plt.figure(figsize=(8, 7))

plt.imshow(cm)

plt.title("PTB-XL Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.xticks(
    range(NUM_CLASSES),
    CLASS_NAMES,
    rotation=45
)

plt.yticks(
    range(NUM_CLASSES),
    CLASS_NAMES
)

for i in range(NUM_CLASSES):

    for j in range(NUM_CLASSES):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.colorbar()

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "confusion_matrix.png",
    dpi=200
)

plt.close()


# ============================================================
# ROC CURVE
# ============================================================

print()
print("=" * 70)
print("ROC / AUC")
print("=" * 70)

y_test_binary = label_binarize(
    y_test,
    classes=np.arange(NUM_CLASSES)
)

plt.figure(figsize=(10, 8))

auc_values = {}

for class_id in range(NUM_CLASSES):

    fpr, tpr, _ = roc_curve(
        y_test_binary[:, class_id],
        probabilities[:, class_id]
    )

    class_auc = auc(
        fpr,
        tpr
    )

    auc_values[
        CLASS_NAMES[class_id]
    ] = float(class_auc)

    plt.plot(
        fpr,
        tpr,
        label=(
            f"{CLASS_NAMES[class_id]} "
            f"(AUC = {class_auc:.4f})"
        )
    )


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("PTB-XL ROC Curves")

plt.legend()

plt.grid(True)

plt.savefig(
    RESULT_DIR / "roc_curve.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# SAVE AUC
# ============================================================

with open(
    RESULT_DIR / "auc_scores.json",
    "w"
) as f:

    json.dump(
        auc_values,
        f,
        indent=2
    )


# ============================================================
# SAVE PREDICTIONS
# ============================================================

np.save(
    RESULT_DIR / "test_predictions.npy",
    predictions
)

np.save(
    RESULT_DIR / "test_probabilities.npy",
    probabilities
)

np.save(
    RESULT_DIR / "test_labels.npy",
    y_test
)


# ============================================================
# SAVE CONFIGURATION
# ============================================================

config = {
    "dataset": "PTB-XL",
    "input_shape": [
        INPUT_LENGTH,
        NUM_LEADS
    ],
    "num_classes": NUM_CLASSES,
    "class_names": CLASS_NAMES,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "architecture": "CNN-BiLSTM",
    "normalization": "per-lead per-record z-score",
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "test_accuracy": float(test_accuracy),
    "test_loss": float(test_loss)
}

with open(
    RESULT_DIR / "model_config.json",
    "w"
) as f:

    json.dump(
        config,
        f,
        indent=2
    )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("PTB-XL TRAINING COMPLETE")
print("=" * 70)

print()
print("Best model:")
print(best_model_path)

print()
print("Final model:")
print(final_model_path)

print()
print("Results:")
print(RESULT_DIR)

print()
print("Generated files:")

for file in sorted(
    RESULT_DIR.iterdir()
):

    print(
        " ",
        file.name
    )

print()
print("=" * 70)
print("READY FOR NEXT STAGE")
print("=" * 70)
