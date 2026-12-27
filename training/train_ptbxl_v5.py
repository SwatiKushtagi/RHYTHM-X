
"""
======================================================================
PTB-XL CNN-BiLSTM TRAINING V5
======================================================================

V5 improvements over V3/V4:
1. Uses the proven CNN-BiLSTM architecture.
2. Standardizes ECG signals using training-set statistics.
3. Uses moderate class weights.
4. Uses targeted minority-class oversampling for HYP.
5. Uses label smoothing.
6. Uses ReduceLROnPlateau.
7. Uses EarlyStopping.
8. Saves best and final models separately.
9. Generates:
   - Accuracy graph
   - Loss graph
   - Classification report
   - Confusion matrix
   - Test predictions
   - Training log
   - Training history
   - ROC curve
   - Per-class metrics
10. Does NOT overwrite V3/V4 files.

Dataset:
    S:\\ECG_Multimodel\\datasets\\ptbxl_processed

Models:
    S:\\ECG_Multimodel\\models

Results:
    S:\\ECG_Multimodel\\results\\ptbxl

======================================================================
"""

import os
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import (
    Conv1D,
    BatchNormalization,
    MaxPooling1D,
    Dropout,
    Bidirectional,
    LSTM,
    GlobalAveragePooling1D,
    Dense
)
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    ReduceLROnPlateau,
    EarlyStopping,
    CSVLogger
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize


# =====================================================================
# CONFIGURATION
# =====================================================================

warnings.filterwarnings("ignore")

SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

# Paths
BASE_DIR = r"S:\ECG_Multimodel"

DATA_DIR = os.path.join(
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

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# =====================================================================
# TRAINING CONFIGURATION
# =====================================================================

BATCH_SIZE = 32

EPOCHS = 25

INITIAL_LEARNING_RATE = 0.0002

MIN_LEARNING_RATE = 0.00001

EARLY_STOPPING_PATIENCE = 7

LR_PATIENCE = 3

LR_FACTOR = 0.5

DROPOUT_RATE = 0.20

LABEL_SMOOTHING = 0.05

NUM_CLASSES = 5

CLASS_NAMES = [
    "NORM",
    "MI",
    "HYP",
    "CD",
    "STTC"
]

# ---------------------------------------------------------------------
# V5 CLASS WEIGHTS
#
# Moderate weights are intentionally used.
#
# HYP is rare, so it receives a stronger weight than V3/V4,
# but not an extreme value that could destabilize training.
# ---------------------------------------------------------------------

CLASS_WEIGHTS = {
    0: 0.55,   # NORM
    1: 1.25,   # MI
    2: 2.50,   # HYP
    3: 1.45,   # CD
    4: 1.25    # STTC
}


# =====================================================================
# V5 OVERSAMPLING CONFIGURATION
# =====================================================================

# HYP is the weakest class in V3/V4.
#
# Instead of massively increasing its class weight, V5 gives HYP
# additional exposure during training.
#
# HYP samples are repeated approximately this many times.
HYP_OVERSAMPLE_FACTOR = 2

# Other classes remain at their normal frequency.
OVERSAMPLE_CLASSES = {
    2: HYP_OVERSAMPLE_FACTOR
}


# =====================================================================
# FILE NAMES
# =====================================================================

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ptbxl_cnn_bilstm_best_v5.keras"
)

FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ptbxl_cnn_bilstm_final_v5.keras"
)

HISTORY_PATH = os.path.join(
    RESULTS_DIR,
    "training_history_v5.json"
)

ACCURACY_PLOT_PATH = os.path.join(
    RESULTS_DIR,
    "accuracy_v5.png"
)

LOSS_PLOT_PATH = os.path.join(
    RESULTS_DIR,
    "loss_v5.png"
)

CLASSIFICATION_REPORT_PATH = os.path.join(
    RESULTS_DIR,
    "classification_report_v5.txt"
)

CONFUSION_MATRIX_PATH = os.path.join(
    RESULTS_DIR,
    "confusion_matrix_v5.png"
)

PREDICTIONS_PATH = os.path.join(
    RESULTS_DIR,
    "test_predictions_v5.csv"
)

TRAINING_LOG_PATH = os.path.join(
    RESULTS_DIR,
    "training_log_v5.csv"
)

ROC_CURVE_PATH = os.path.join(
    RESULTS_DIR,
    "roc_curve_v5.png"
)

PER_CLASS_METRICS_PATH = os.path.join(
    RESULTS_DIR,
    "per_class_metrics_v5.csv"
)


# =====================================================================
# HEADER
# =====================================================================

print("=" * 70)
print("PTB-XL CNN-BiLSTM TRAINING V5")
print("=" * 70)

print("\nDataset directory:")
print(DATA_DIR)

print("\nModel directory:")
print(MODEL_DIR)

print("\nResults directory:")
print(RESULTS_DIR)


# =====================================================================
# DATASET VERIFICATION
# =====================================================================

print("\n" + "=" * 70)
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

all_files_present = True

for filename in required_files:

    path = os.path.join(DATA_DIR, filename)

    if os.path.exists(path):
        print(f"[OK] {filename}")
    else:
        print(f"[ERROR] Missing: {filename}")
        all_files_present = False

if not all_files_present:
    raise FileNotFoundError(
        "One or more required PTB-XL processed dataset files are missing."
    )


# =====================================================================
# LOAD DATASET
# =====================================================================

print("\n" + "=" * 70)
print("LOADING DATASET")
print("=" * 70)

X_train = np.load(
    os.path.join(DATA_DIR, "X_train.npy")
)

y_train = np.load(
    os.path.join(DATA_DIR, "y_train.npy")
)

X_val = np.load(
    os.path.join(DATA_DIR, "X_val.npy")
)

y_val = np.load(
    os.path.join(DATA_DIR, "y_val.npy")
)

X_test = np.load(
    os.path.join(DATA_DIR, "X_test.npy")
)

y_test = np.load(
    os.path.join(DATA_DIR, "y_test.npy")
)

print(f"\nTrain X: {X_train.shape}")
print(f"Train y: {y_train.shape}")

print(f"Val X:   {X_val.shape}")
print(f"Val y:   {y_val.shape}")

print(f"Test X:  {X_test.shape}")
print(f"Test y:  {y_test.shape}")


# =====================================================================
# SHAPE VALIDATION
# =====================================================================

print("\n" + "=" * 70)
print("SHAPE VALIDATION")
print("=" * 70)

assert X_train.ndim == 3
assert X_val.ndim == 3
assert X_test.ndim == 3

assert X_train.shape[1] == 5000
assert X_train.shape[2] == 12

assert X_val.shape[1:] == X_train.shape[1:]
assert X_test.shape[1:] == X_train.shape[1:]

assert len(X_train) == len(y_train)
assert len(X_val) == len(y_val)
assert len(X_test) == len(y_test)

print("[PASS] Input shapes")
print("[PASS] Label lengths")


# =====================================================================
# LABEL VALIDATION
# =====================================================================

print("\n" + "=" * 70)
print("LABEL VALIDATION")
print("=" * 70)

unique_labels = np.unique(y_train)

print("Labels found:", unique_labels)

assert set(unique_labels).issubset(set(range(NUM_CLASSES)))

print("[PASS] Labels are within 0-4")


# =====================================================================
# TRAINING CLASS DISTRIBUTION
# =====================================================================

print("\n" + "=" * 70)
print("TRAINING CLASS DISTRIBUTION")
print("=" * 70)

train_counts = {}

for class_id in range(NUM_CLASSES):

    count = int(np.sum(y_train == class_id))

    train_counts[class_id] = count

    print(
        f"{class_id} - {CLASS_NAMES[class_id]:5s} : {count}"
    )


# =====================================================================
# V5 CLASS WEIGHTS
# =====================================================================

print("\n" + "=" * 70)
print("V5 MODERATE CLASS WEIGHTS")
print("=" * 70)

for class_id in range(NUM_CLASSES):

    print(
        f"{class_id} - "
        f"{CLASS_NAMES[class_id]:5s} : "
        f"{CLASS_WEIGHTS[class_id]:.4f}"
    )


# =====================================================================
# DATA NORMALIZATION
# =====================================================================

print("\n" + "=" * 70)
print("NORMALIZING DATASETS")
print("=" * 70)

print("Calculating training statistics...")

# Calculate mean/std per ECG lead.
#
# Keep dimensions:
# mean shape -> (1, 1, 12)
# std shape  -> (1, 1, 12)

train_mean = np.mean(
    X_train,
    axis=(0, 1),
    keepdims=True
)

train_std = np.std(
    X_train,
    axis=(0, 1),
    keepdims=True
)

# Avoid division by zero
train_std = np.where(
    train_std < 1e-8,
    1.0,
    train_std
)

print("Normalizing training data...")

X_train = (
    X_train - train_mean
) / train_std

print("Normalizing validation data...")

X_val = (
    X_val - train_mean
) / train_std

print("Normalizing test data...")

X_test = (
    X_test - train_mean
) / train_std

print("[OK] Dataset normalization complete")


# =====================================================================
# NUMERICAL VALIDATION
# =====================================================================

print("\n" + "=" * 70)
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

if (
    np.isnan(X_train).any()
    or np.isinf(X_train).any()
    or np.isnan(X_val).any()
    or np.isinf(X_val).any()
    or np.isnan(X_test).any()
    or np.isinf(X_test).any()
):

    raise ValueError(
        "NaN or Inf values found after normalization."
    )

print("[PASS] No NaN/Inf values")


# =====================================================================
# V5 TARGETED HYP OVERSAMPLING
# =====================================================================

print("\n" + "=" * 70)
print("V5 TARGETED HYP OVERSAMPLING")
print("=" * 70)

print(
    "Original training samples:",
    len(X_train)
)

print(
    "HYP oversampling factor:",
    HYP_OVERSAMPLE_FACTOR
)

hyp_indices = np.where(
    y_train == 2
)[0]

print(
    "Original HYP samples:",
    len(hyp_indices)
)

if HYP_OVERSAMPLE_FACTOR > 1:

    additional_indices = np.tile(
        hyp_indices,
        HYP_OVERSAMPLE_FACTOR - 1
    )

    X_train_extra = X_train[
        additional_indices
    ]

    y_train_extra = y_train[
        additional_indices
    ]

    X_train = np.concatenate(
        [
            X_train,
            X_train_extra
        ],
        axis=0
    )

    y_train = np.concatenate(
        [
            y_train,
            y_train_extra
        ],
        axis=0
    )

print(
    "Training samples after oversampling:",
    len(X_train)
)

for class_id in range(NUM_CLASSES):

    count = int(
        np.sum(y_train == class_id)
    )

    print(
        f"{class_id} - "
        f"{CLASS_NAMES[class_id]:5s} : "
        f"{count}"
    )


# =====================================================================
# SHUFFLE OVERSAMPLED TRAINING DATA
# =====================================================================

print("\nShuffling training data...")

shuffle_rng = np.random.default_rng(SEED)

shuffle_indices = shuffle_rng.permutation(
    len(X_train)
)

X_train = X_train[
    shuffle_indices
]

y_train = y_train[
    shuffle_indices
]

print("[OK] Training data shuffled")


# =====================================================================
# CREATE SAMPLE WEIGHTS
# =====================================================================

print("\n" + "=" * 70)
print("CREATING SAMPLE WEIGHTS")
print("=" * 70)

sample_weights = np.array(
    [
        CLASS_WEIGHTS[int(label)]
        for label in y_train
    ],
    dtype=np.float32
)

print("[OK] Sample weights created")

print(
    "Minimum sample weight:",
    float(np.min(sample_weights))
)

print(
    "Maximum sample weight:",
    float(np.max(sample_weights))
)


# =====================================================================
# ONE-HOT ENCODING
# =====================================================================

print("\n" + "=" * 70)
print("CREATING ONE-HOT LABELS")
print("=" * 70)

y_train_cat = tf.keras.utils.to_categorical(
    y_train,
    NUM_CLASSES
)

y_val_cat = tf.keras.utils.to_categorical(
    y_val,
    NUM_CLASSES
)

y_test_cat = tf.keras.utils.to_categorical(
    y_test,
    NUM_CLASSES
)

print(
    "Train labels:",
    y_train_cat.shape
)

print(
    "Validation labels:",
    y_val_cat.shape
)

print(
    "Test labels:",
    y_test_cat.shape
)


# =====================================================================
# CREATE TF.DATA PIPELINES
# =====================================================================

print("\n" + "=" * 70)
print("CREATING DATA PIPELINES")
print("=" * 70)

train_dataset = tf.data.Dataset.from_tensor_slices(
    (
        X_train.astype(np.float32),
        y_train_cat.astype(np.float32),
        sample_weights.astype(np.float32)
    )
)

train_dataset = (
    train_dataset
    .shuffle(
        buffer_size=min(
            len(X_train),
            10000
        ),
        seed=SEED,
        reshuffle_each_iteration=True
    )
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

val_dataset = tf.data.Dataset.from_tensor_slices(
    (
        X_val.astype(np.float32),
        y_val_cat.astype(np.float32)
    )
)

val_dataset = (
    val_dataset
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

test_dataset = tf.data.Dataset.from_tensor_slices(
    (
        X_test.astype(np.float32),
        y_test_cat.astype(np.float32)
    )
)

test_dataset = (
    test_dataset
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

print("[OK] Training pipeline")
print("[OK] Validation pipeline")
print("[OK] Test pipeline")


# =====================================================================
# TEST DATA PIPELINE
# =====================================================================

print("\n" + "=" * 70)
print("TESTING DATA PIPELINE")
print("=" * 70)

train_batch = next(
    iter(train_dataset)
)

batch_x, batch_y, batch_w = train_batch

print(
    "Batch ECG shape:",
    batch_x.shape
)

print(
    "Batch labels shape:",
    batch_y.shape
)

print(
    "Batch weights shape:",
    batch_w.shape
)

print("[PASS] Data pipeline test")


# =====================================================================
# BUILD MODEL
# =====================================================================

print("\n" + "=" * 70)
print("BUILDING CNN-BiLSTM MODEL V5")
print("=" * 70)


def build_model():

    inputs = Input(
        shape=(5000, 12),
        name="ecg_input"
    )

    # ---------------------------------------------------------------
    # CNN BLOCK 1
    # ---------------------------------------------------------------

    x = Conv1D(
        filters=32,
        kernel_size=7,
        padding="same",
        activation="relu",
        name="conv1"
    )(inputs)

    x = BatchNormalization(
        name="bn1"
    )(x)

    x = MaxPooling1D(
        pool_size=2,
        name="pool1"
    )(x)

    x = Dropout(
        DROPOUT_RATE,
        name="dropout_cnn1"
    )(x)

    # ---------------------------------------------------------------
    # CNN BLOCK 2
    # ---------------------------------------------------------------

    x = Conv1D(
        filters=64,
        kernel_size=5,
        padding="same",
        activation="relu",
        name="conv2"
    )(x)

    x = BatchNormalization(
        name="bn2"
    )(x)

    x = MaxPooling1D(
        pool_size=2,
        name="pool2"
    )(x)

    x = Dropout(
        DROPOUT_RATE,
        name="dropout_cnn2"
    )(x)

    # ---------------------------------------------------------------
    # CNN BLOCK 3
    # ---------------------------------------------------------------

    x = Conv1D(
        filters=128,
        kernel_size=5,
        padding="same",
        activation="relu",
        name="conv3"
    )(x)

    x = BatchNormalization(
        name="bn3"
    )(x)

    x = MaxPooling1D(
        pool_size=2,
        name="pool3"
    )(x)

    x = Dropout(
        DROPOUT_RATE,
        name="dropout_cnn3"
    )(x)

    # ---------------------------------------------------------------
    # CNN BLOCK 4
    # ---------------------------------------------------------------

    x = Conv1D(
        filters=128,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="conv4"
    )(x)

    x = BatchNormalization(
        name="bn4"
    )(x)

    x = MaxPooling1D(
        pool_size=2,
        name="pool4"
    )(x)

    # ---------------------------------------------------------------
    # BiLSTM
    # ---------------------------------------------------------------

    x = Bidirectional(
        LSTM(
            64,
            return_sequences=True,
            dropout=0.10,
            recurrent_dropout=0.0
        ),
        name="bilstm"
    )(x)

    # ---------------------------------------------------------------
    # GLOBAL POOLING
    # ---------------------------------------------------------------

    x = GlobalAveragePooling1D(
        name="global_average_pooling"
    )(x)

    # ---------------------------------------------------------------
    # DENSE
    # ---------------------------------------------------------------

    x = Dense(
        128,
        activation="relu",
        name="dense1"
    )(x)

    x = BatchNormalization(
        name="dense_bn"
    )(x)

    x = Dropout(
        0.30,
        name="dropout"
    )(x)

    # ---------------------------------------------------------------
    # OUTPUT
    # ---------------------------------------------------------------

    outputs = Dense(
        NUM_CLASSES,
        activation="softmax",
        name="prediction"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="PTBXL_CNN_BiLSTM_V5"
    )

    return model


model = build_model()

model.summary()


# =====================================================================
# COMPILE MODEL
# =====================================================================

print("\n" + "=" * 70)
print("COMPILING MODEL")
print("=" * 70)

loss_function = CategoricalCrossentropy(
    label_smoothing=LABEL_SMOOTHING
)

optimizer = Adam(
    learning_rate=INITIAL_LEARNING_RATE
)

model.compile(
    optimizer=optimizer,
    loss=loss_function,
    metrics=[
        "accuracy"
    ]
)

print(
    "Learning rate:",
    INITIAL_LEARNING_RATE
)

print(
    "Label smoothing:",
    LABEL_SMOOTHING
)

print("[OK] Model compiled")


# =====================================================================
# CALLBACKS
# =====================================================================

print("\n" + "=" * 70)
print("CONFIGURING CALLBACKS")
print("=" * 70)

checkpoint = ModelCheckpoint(
    BEST_MODEL_PATH,
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=LR_FACTOR,
    patience=LR_PATIENCE,
    min_lr=MIN_LEARNING_RATE,
    verbose=1
)

early_stopping = EarlyStopping(
    monitor="val_accuracy",
    mode="max",
    patience=EARLY_STOPPING_PATIENCE,
    restore_best_weights=True,
    verbose=1
)

csv_logger = CSVLogger(
    TRAINING_LOG_PATH,
    append=False
)

callbacks = [
    checkpoint,
    reduce_lr,
    early_stopping,
    csv_logger
]

print("[OK] Checkpoint")
print("[OK] ReduceLROnPlateau")
print("[OK] EarlyStopping")
print("[OK] CSVLogger")


# =====================================================================
# START TRAINING
# =====================================================================

print("\n" + "=" * 70)
print("STARTING PTB-XL TRAINING V5")
print("=" * 70)

print("\nBatch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print(
    "Learning rate:",
    INITIAL_LEARNING_RATE
)

print(
    "Original training samples:",
    len(y_train) // HYP_OVERSAMPLE_FACTOR
    if HYP_OVERSAMPLE_FACTOR > 1
    else len(y_train)
)

print(
    "Training samples after oversampling:",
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
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)


# =====================================================================
# SAVE FINAL MODEL
# =====================================================================

print("\n" + "=" * 70)
print("SAVING MODELS")
print("=" * 70)

model.save(
    FINAL_MODEL_PATH
)

print("\nFinal model saved:")
print(FINAL_MODEL_PATH)

print("\nBest model saved:")
print(BEST_MODEL_PATH)


# =====================================================================
# SAVE TRAINING HISTORY
# =====================================================================

history_dict = {}

for key, values in history.history.items():

    history_dict[key] = [
        float(value)
        for value in values
    ]

with open(
    HISTORY_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        history_dict,
        f,
        indent=4
    )

print("\nTraining history saved:")
print(HISTORY_PATH)


# =====================================================================
# TRAINING ACCURACY GRAPH
# =====================================================================

print("\n" + "=" * 70)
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
    "PTB-XL CNN-BiLSTM V5 Accuracy"
)

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    ACCURACY_PLOT_PATH,
    dpi=300
)

plt.close()

print(
    "Accuracy graph saved:"
)

print(
    ACCURACY_PLOT_PATH
)


# =====================================================================
# TRAINING LOSS GRAPH
# =====================================================================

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
    "PTB-XL CNN-BiLSTM V5 Loss"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    LOSS_PLOT_PATH,
    dpi=300
)

plt.close()

print(
    "Loss graph saved:"
)

print(
    LOSS_PLOT_PATH
)


# =====================================================================
# LOAD BEST MODEL
# =====================================================================

print("\n" + "=" * 70)
print("LOADING BEST MODEL FOR TESTING")
print("=" * 70)

best_model = tf.keras.models.load_model(
    BEST_MODEL_PATH
)

print("[OK] Best model loaded")


# =====================================================================
# TEST EVALUATION
# =====================================================================

print("\n" + "=" * 70)
print("EVALUATING ON TEST DATA")
print("=" * 70)

test_results = best_model.evaluate(
    test_dataset,
    verbose=1
)

test_loss = float(
    test_results[0]
)

test_accuracy = float(
    test_results[1]
)

print(
    "\nTest Loss:",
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


# =====================================================================
# GENERATE TEST PREDICTIONS
# =====================================================================

print("\n" + "=" * 70)
print("GENERATING TEST PREDICTIONS")
print("=" * 70)

y_probability = best_model.predict(
    X_test.astype(np.float32),
    batch_size=BATCH_SIZE,
    verbose=1
)

y_pred = np.argmax(
    y_probability,
    axis=1
)

print("[OK] Predictions generated")


# =====================================================================
# CLASSIFICATION REPORT
# =====================================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

report = classification_report(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)

print(report)

with open(
    CLASSIFICATION_REPORT_PATH,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "PTB-XL CNN-BiLSTM V5\n"
    )

    f.write(
        "=" * 70 + "\n\n"
    )

    f.write(
        f"Test Accuracy: "
        f"{test_accuracy * 100:.2f}%\n\n"
    )

    f.write(report)

print(
    "Classification report saved:"
)

print(
    CLASSIFICATION_REPORT_PATH
)


# =====================================================================
# ADDITIONAL METRICS
# =====================================================================

macro_precision = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    y_pred
)

print("\n" + "=" * 70)
print("ADDITIONAL METRICS")
print("=" * 70)

print(
    f"Macro Precision : {macro_precision:.4f}"
)

print(
    f"Macro Recall    : {macro_recall:.4f}"
)

print(
    f"Macro F1        : {macro_f1:.4f}"
)

print(
    f"Weighted F1     : {weighted_f1:.4f}"
)

print(
    f"Balanced Acc.   : {balanced_accuracy:.4f}"
)


# =====================================================================
# CONFUSION MATRIX
# =====================================================================

print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES))
)

print(cm)

plt.figure(
    figsize=(8, 7)
)

plt.imshow(cm)

plt.title(
    "PTB-XL CNN-BiLSTM V5 Confusion Matrix"
)

plt.colorbar()

tick_marks = np.arange(
    NUM_CLASSES
)

plt.xticks(
    tick_marks,
    CLASS_NAMES,
    rotation=45
)

plt.yticks(
    tick_marks,
    CLASS_NAMES
)

threshold = cm.max() / 2.0

for i in range(NUM_CLASSES):

    for j in range(NUM_CLASSES):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="white"
            if cm[i, j] > threshold
            else "black"
        )

plt.ylabel(
    "True Label"
)

plt.xlabel(
    "Predicted Label"
)

plt.tight_layout()

plt.savefig(
    CONFUSION_MATRIX_PATH,
    dpi=300
)

plt.close()

print(
    "Confusion matrix saved:"
)

print(
    CONFUSION_MATRIX_PATH
)


# =====================================================================
# TEST PREDICTIONS CSV
# =====================================================================

print("\n" + "=" * 70)
print("SAVING TEST PREDICTIONS")
print("=" * 70)

prediction_data = pd.DataFrame(
    {
        "true_label": y_test,
        "true_class": [
            CLASS_NAMES[int(x)]
            for x in y_test
        ],
        "predicted_label": y_pred,
        "predicted_class": [
            CLASS_NAMES[int(x)]
            for x in y_pred
        ],
        "confidence": np.max(
            y_probability,
            axis=1
        )
    }
)

for class_id, class_name in enumerate(
    CLASS_NAMES
):

    prediction_data[
        f"prob_{class_name}"
    ] = y_probability[:, class_id]

prediction_data.to_csv(
    PREDICTIONS_PATH,
    index=False
)

print(
    "Test predictions saved:"
)

print(
    PREDICTIONS_PATH
)


# =====================================================================
# PER-CLASS METRICS
# =====================================================================

print("\n" + "=" * 70)
print("PER-CLASS METRICS")
print("=" * 70)

precision_values = precision_score(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    average=None,
    zero_division=0
)

recall_values = recall_score(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    average=None,
    zero_division=0
)

f1_values = f1_score(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    average=None,
    zero_division=0
)

support_values = np.bincount(
    y_test,
    minlength=NUM_CLASSES
)

per_class_data = []

for class_id in range(NUM_CLASSES):

    precision_value = float(
        precision_values[class_id]
    )

    recall_value = float(
        recall_values[class_id]
    )

    f1_value = float(
        f1_values[class_id]
    )

    support_value = int(
        support_values[class_id]
    )

    print(
        f"{CLASS_NAMES[class_id]:5s} | "
        f"Precision: {precision_value:.4f} | "
        f"Recall: {recall_value:.4f} | "
        f"F1: {f1_value:.4f}"
    )

    per_class_data.append(
        {
            "class": CLASS_NAMES[class_id],
            "precision": precision_value,
            "recall": recall_value,
            "f1_score": f1_value,
            "support": support_value
        }
    )

per_class_df = pd.DataFrame(
    per_class_data
)

per_class_df.to_csv(
    PER_CLASS_METRICS_PATH,
    index=False
)

print(
    "\nPer-class metrics saved:"
)

print(
    PER_CLASS_METRICS_PATH
)


# =====================================================================
# ROC CURVE
# =====================================================================

print("\n" + "=" * 70)
print("GENERATING ROC CURVE")
print("=" * 70)

y_test_binary = label_binarize(
    y_test,
    classes=list(range(NUM_CLASSES))
)

plt.figure(
    figsize=(10, 8)
)

roc_auc_values = {}

for class_id in range(NUM_CLASSES):

    fpr, tpr, _ = roc_curve(
        y_test_binary[:, class_id],
        y_probability[:, class_id]
    )

    class_auc = auc(
        fpr,
        tpr
    )

    roc_auc_values[
        CLASS_NAMES[class_id]
    ] = float(class_auc)

    plt.plot(
        fpr,
        tpr,
        label=(
            f"{CLASS_NAMES[class_id]} "
            f"(AUC = {class_auc:.3f})"
        )
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "PTB-XL CNN-BiLSTM V5 ROC Curve"
)

plt.legend(
    loc="lower right"
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    ROC_CURVE_PATH,
    dpi=300
)

plt.close()

print(
    "ROC curve saved:"
)

print(
    ROC_CURVE_PATH
)

print("\nPer-class ROC-AUC:")

for class_name, class_auc in roc_auc_values.items():

    print(
        f"{class_name:5s}: {class_auc:.4f}"
    )


# =====================================================================
# APPEND FINAL METRICS TO CLASSIFICATION REPORT
# =====================================================================

with open(
    CLASSIFICATION_REPORT_PATH,
    "a",
    encoding="utf-8"
) as f:

    f.write("\n\n")
    f.write("=" * 70)
    f.write("\nADDITIONAL METRICS\n")
    f.write("=" * 70)
    f.write("\n")

    f.write(
        f"Macro Precision : "
        f"{macro_precision:.4f}\n"
    )

    f.write(
        f"Macro Recall    : "
        f"{macro_recall:.4f}\n"
    )

    f.write(
        f"Macro F1        : "
        f"{macro_f1:.4f}\n"
    )

    f.write(
        f"Weighted F1     : "
        f"{weighted_f1:.4f}\n"
    )

    f.write(
        f"Balanced Accuracy: "
        f"{balanced_accuracy:.4f}\n"
    )

    f.write("\nROC-AUC:\n")

    for class_name, class_auc in roc_auc_values.items():

        f.write(
            f"{class_name}: "
            f"{class_auc:.4f}\n"
        )


# =====================================================================
# FINAL SUMMARY
# =====================================================================

print("\n" + "=" * 70)
print("PTB-XL CNN-BiLSTM TRAINING V5 COMPLETE")
print("=" * 70)

print(
    f"\nFinal Test Accuracy: "
    f"{test_accuracy * 100:.2f}%"
)

print(
    f"Macro F1: "
    f"{macro_f1:.4f}"
)

print(
    f"Weighted F1: "
    f"{weighted_f1:.4f}"
)

print(
    f"Balanced Accuracy: "
    f"{balanced_accuracy:.4f}"
)

print("\nFiles created:")

print(BEST_MODEL_PATH)
print(FINAL_MODEL_PATH)
print(HISTORY_PATH)
print(ACCURACY_PLOT_PATH)
print(LOSS_PLOT_PATH)
print(CLASSIFICATION_REPORT_PATH)
print(CONFUSION_MATRIX_PATH)
print(PREDICTIONS_PATH)
print(TRAINING_LOG_PATH)
print(ROC_CURVE_PATH)
print(PER_CLASS_METRICS_PATH)

print("\n" + "=" * 70)
print("V5 FINISHED SUCCESSFULLY")
print("=" * 70)

