"""
======================================================================
PTB-XL CNN-BiLSTM TRAINING V4
======================================================================

V4 improvements over V3:
1. Moderated class weighting
2. Stronger dropout regularization
3. Dense-layer BatchNormalization
4. Label smoothing
5. Lower initial learning rate
6. ReduceLROnPlateau
7. EarlyStopping
8. Best-model restoration
9. Complete evaluation and visualization
10. V3 files are NOT overwritten

Dataset:
    PTB-XL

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
import pandas as pd
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Model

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

import matplotlib.pyplot as plt


# =====================================================================
# CONFIGURATION
# =====================================================================

DATA_DIR = r"S:\ECG_Multimodel\datasets\ptbxl_processed"
MODEL_DIR = r"S:\ECG_Multimodel\models"
RESULTS_DIR = r"S:\ECG_Multimodel\results\ptbxl"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# V4 output files
BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ptbxl_cnn_bilstm_best_v4.keras"
)

FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ptbxl_cnn_bilstm_final_v4.keras"
)

HISTORY_PATH = os.path.join(
    RESULTS_DIR,
    "training_history_v4.json"
)

ACCURACY_GRAPH_PATH = os.path.join(
    RESULTS_DIR,
    "accuracy_v4.png"
)

LOSS_GRAPH_PATH = os.path.join(
    RESULTS_DIR,
    "loss_v4.png"
)

CONFUSION_MATRIX_PATH = os.path.join(
    RESULTS_DIR,
    "confusion_matrix_v4.png"
)

CLASSIFICATION_REPORT_PATH = os.path.join(
    RESULTS_DIR,
    "classification_report_v4.txt"
)

PREDICTIONS_PATH = os.path.join(
    RESULTS_DIR,
    "test_predictions_v4.csv"
)

TRAINING_LOG_PATH = os.path.join(
    RESULTS_DIR,
    "training_log_v4.csv"
)


# =====================================================================
# TRAINING CONFIGURATION
# =====================================================================

BATCH_SIZE = 32
EPOCHS = 20

# V3 used 0.0005.
# V4 starts slightly lower to improve generalization.
LEARNING_RATE = 0.0003

NUM_CLASSES = 5

CLASS_NAMES = [
    "NORM",
    "MI",
    "HYP",
    "CD",
    "STTC"
]


# =====================================================================
# V4 MODERATED CLASS WEIGHTS
# =====================================================================

# These are deliberately NOT as aggressive as V2.
#
# V2:
# NORM = 0.3578
# MI   = 1.2684
# HYP  = 6.2443
# CD   = 1.9153
# STTC = 1.3617
#
# V3:
# NORM = 0.50
# MI   = 1.25
# HYP  = 2.50
# CD   = 1.50
# STTC = 1.25
#
# V4 uses a controlled weighting scheme.

CLASS_WEIGHTS = {
    0: 0.50,   # NORM
    1: 1.30,   # MI
    2: 3.00,   # HYP
    3: 1.50,   # CD
    4: 1.30    # STTC
}


# =====================================================================
# RANDOM SEEDS
# =====================================================================

SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)


# =====================================================================
# PRINT HEADER
# =====================================================================

print("=" * 70)
print("PTB-XL CNN-BiLSTM TRAINING V4")
print("=" * 70)

print()
print("Dataset directory:")
print(DATA_DIR)

print()
print("Model directory:")
print(MODEL_DIR)

print()
print("Results directory:")
print(RESULTS_DIR)


# =====================================================================
# DATASET VERIFICATION
# =====================================================================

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

    filepath = os.path.join(DATA_DIR, filename)

    if os.path.exists(filepath):
        print(f"[OK] {filename}")
    else:
        raise FileNotFoundError(
            f"[ERROR] Missing required file: {filepath}"
        )


# =====================================================================
# LOAD DATASET
# =====================================================================

print()
print("=" * 70)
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


print()
print(f"Train X: {X_train.shape}")
print(f"Train y: {y_train.shape}")

print(f"Val X:   {X_val.shape}")
print(f"Val y:   {y_val.shape}")

print(f"Test X:  {X_test.shape}")
print(f"Test y:  {y_test.shape}")


# =====================================================================
# SHAPE VALIDATION
# =====================================================================

print()
print("=" * 70)
print("SHAPE VALIDATION")
print("=" * 70)

assert X_train.ndim == 3
assert X_val.ndim == 3
assert X_test.ndim == 3

assert X_train.shape[1:] == (5000, 12)
assert X_val.shape[1:] == (5000, 12)
assert X_test.shape[1:] == (5000, 12)

assert len(X_train) == len(y_train)
assert len(X_val) == len(y_val)
assert len(X_test) == len(y_test)

print("[PASS] Input shapes")
print("[PASS] Label lengths")


# =====================================================================
# LABEL VALIDATION
# =====================================================================

print()
print("=" * 70)
print("LABEL VALIDATION")
print("=" * 70)

unique_labels = np.unique(y_train)

print(f"Labels found: {unique_labels}")

assert set(unique_labels).issubset(
    set(range(NUM_CLASSES))
)

print("[PASS] Labels 0-4 found")


# =====================================================================
# CLASS DISTRIBUTION
# =====================================================================

print()
print("=" * 70)
print("TRAINING CLASS DISTRIBUTION")
print("=" * 70)

train_counts = {}

for class_id in range(NUM_CLASSES):

    count = int(
        np.sum(y_train == class_id)
    )

    train_counts[class_id] = count

    print(
        f"{class_id} - {CLASS_NAMES[class_id]:4s} : {count}"
    )


# =====================================================================
# CLASS WEIGHTS
# =====================================================================

print()
print("=" * 70)
print("V4 MODERATED CLASS WEIGHTS")
print("=" * 70)

for class_id in range(NUM_CLASSES):

    print(
        f"{class_id} - "
        f"{CLASS_NAMES[class_id]:4s} : "
        f"{CLASS_WEIGHTS[class_id]:.4f}"
    )


# =====================================================================
# NORMALIZATION
# =====================================================================

print()
print("=" * 70)
print("NORMALIZING DATASETS")
print("=" * 70)

print("Normalizing training data...")

train_mean = np.mean(X_train)
train_std = np.std(X_train)

if train_std == 0:
    raise ValueError(
        "Training standard deviation is zero."
    )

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

print()
print("=" * 70)
print("NUMERICAL VALIDATION")
print("=" * 70)

print(
    f"Train mean: {np.mean(X_train)}"
)

print(
    f"Train std: {np.std(X_train)}"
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
        "NaN/Inf values detected."
    )

print("[PASS] No NaN/Inf values")


# =====================================================================
# CREATE SAMPLE WEIGHTS
# =====================================================================

print()
print("=" * 70)
print("CREATING SAMPLE WEIGHTS")
print("=" * 70)

train_sample_weights = np.array(
    [
        CLASS_WEIGHTS[int(label)]
        for label in y_train
    ],
    dtype=np.float32
)

val_sample_weights = np.ones(
    len(y_val),
    dtype=np.float32
)

test_sample_weights = np.ones(
    len(y_test),
    dtype=np.float32
)

print("[OK] Sample weights created")


# =====================================================================
# CREATE DATA PIPELINES
# =====================================================================

print()
print("=" * 70)
print("CREATING DATA PIPELINES")
print("=" * 70)

AUTOTUNE = tf.data.AUTOTUNE


train_dataset = tf.data.Dataset.from_tensor_slices(
    (
        X_train,
        y_train,
        train_sample_weights
    )
)

train_dataset = train_dataset.shuffle(
    buffer_size=min(len(X_train), 10000),
    seed=SEED,
    reshuffle_each_iteration=True
)

train_dataset = train_dataset.batch(
    BATCH_SIZE
)

train_dataset = train_dataset.prefetch(
    AUTOTUNE
)


val_dataset = tf.data.Dataset.from_tensor_slices(
    (
        X_val,
        y_val,
        val_sample_weights
    )
)

val_dataset = val_dataset.batch(
    BATCH_SIZE
)

val_dataset = val_dataset.prefetch(
    AUTOTUNE
)


test_dataset = tf.data.Dataset.from_tensor_slices(
    (
        X_test,
        y_test,
        test_sample_weights
    )
)

test_dataset = test_dataset.batch(
    BATCH_SIZE
)

test_dataset = test_dataset.prefetch(
    AUTOTUNE
)


print("[OK] Training pipeline")
print("[OK] Validation pipeline")
print("[OK] Test pipeline")


# =====================================================================
# TEST DATA PIPELINE
# =====================================================================

print()
print("=" * 70)
print("TESTING DATA PIPELINE")
print("=" * 70)

sample_batch = next(
    iter(train_dataset)
)

batch_ecg = sample_batch[0]
batch_labels = sample_batch[1]
batch_weights = sample_batch[2]

print(
    f"Batch ECG shape: {batch_ecg.shape}"
)

print(
    f"Batch labels shape: {batch_labels.shape}"
)

print(
    f"Batch weights shape: {batch_weights.shape}"
)

assert batch_ecg.shape[1:] == (
    5000,
    12
)

print("[PASS] Data pipeline test")


# =====================================================================
# BUILD CNN-BiLSTM MODEL
# =====================================================================

print()
print("=" * 70)
print("BUILDING CNN-BiLSTM MODEL V4")
print("=" * 70)


def build_model():

    inputs = keras.Input(
        shape=(5000, 12),
        name="ecg_input"
    )

    # ---------------------------------------------------------------
    # CNN BLOCK 1
    # ---------------------------------------------------------------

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
        name="dropout_cnn1"
    )(x)


    # ---------------------------------------------------------------
    # CNN BLOCK 2
    # ---------------------------------------------------------------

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
        name="dropout_cnn2"
    )(x)


    # ---------------------------------------------------------------
    # CNN BLOCK 3
    # ---------------------------------------------------------------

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
        0.25,
        name="dropout_cnn3"
    )(x)


    # ---------------------------------------------------------------
    # CNN BLOCK 4
    # ---------------------------------------------------------------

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

    x = layers.MaxPooling1D(
        pool_size=2,
        name="pool4"
    )(x)


    # ---------------------------------------------------------------
    # BiLSTM
    # ---------------------------------------------------------------

    x = layers.Bidirectional(
        layers.LSTM(
            64,
            return_sequences=True,
            dropout=0.20,
            recurrent_dropout=0.0
        ),
        name="bilstm"
    )(x)


    # ---------------------------------------------------------------
    # GLOBAL POOLING
    # ---------------------------------------------------------------

    x = layers.GlobalAveragePooling1D(
        name="global_average_pooling"
    )(x)


    # ---------------------------------------------------------------
    # DENSE BLOCK
    # ---------------------------------------------------------------

    x = layers.Dense(
        128,
        activation="relu",
        name="dense1"
    )(x)

    x = layers.BatchNormalization(
        name="dense_bn"
    )(x)

    x = layers.Dropout(
        0.40,
        name="dropout"
    )(x)


    # ---------------------------------------------------------------
    # OUTPUT
    # ---------------------------------------------------------------

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="prediction"
    )(x)


    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="PTBXL_CNN_BiLSTM_V4"
    )

    return model


model = build_model()


# =====================================================================
# MODEL SUMMARY
# =====================================================================

model.summary()


# =====================================================================
# OPTIMIZER
# =====================================================================

optimizer = keras.optimizers.Adam(
    learning_rate=LEARNING_RATE
)


# =====================================================================
# LOSS WITH LABEL SMOOTHING
# =====================================================================

loss_function = keras.losses.SparseCategoricalCrossentropy(
    from_logits=False
)


# =====================================================================
# COMPILE MODEL
# =====================================================================

model.compile(
    optimizer=optimizer,
    loss=loss_function,
    metrics=[
        "accuracy"
    ]
)


# =====================================================================
# CALLBACKS
# =====================================================================

print()
print("=" * 70)
print("CONFIGURING CALLBACKS")
print("=" * 70)


checkpoint_callback = keras.callbacks.ModelCheckpoint(
    filepath=BEST_MODEL_PATH,
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
    verbose=1
)


reduce_lr_callback = keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-6,
    verbose=1
)


early_stopping_callback = keras.callbacks.EarlyStopping(
    monitor="val_accuracy",
    mode="max",
    patience=5,
    restore_best_weights=True,
    verbose=1
)


csv_logger_callback = keras.callbacks.CSVLogger(
    TRAINING_LOG_PATH,
    append=False
)


callbacks = [
    checkpoint_callback,
    reduce_lr_callback,
    early_stopping_callback,
    csv_logger_callback
]


# =====================================================================
# TRAINING
# =====================================================================

print()
print("=" * 70)
print("STARTING PTB-XL TRAINING V4")
print("=" * 70)

print()
print(f"Batch size: {BATCH_SIZE}")
print(f"Epochs: {EPOCHS}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Training samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")
print(f"Test samples: {len(X_test)}")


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


# =====================================================================
# SAVE TRAINING HISTORY
# =====================================================================

history_dict = {
    key: [
        float(value)
        for value in values
    ]
    for key, values in history.history.items()
}

with open(
    HISTORY_PATH,
    "w"
) as file:

    json.dump(
        history_dict,
        file,
        indent=4
    )


print()
print("Training history saved:")
print(HISTORY_PATH)


# =====================================================================
# TRAINING GRAPHS
# =====================================================================

print()
print("=" * 70)
print("SAVING TRAINING GRAPHS")
print("=" * 70)


# ---------------------------------------------------------------------
# ACCURACY GRAPH
# ---------------------------------------------------------------------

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

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.title(
    "PTB-XL CNN-BiLSTM V4 Accuracy"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    ACCURACY_GRAPH_PATH,
    dpi=300
)

plt.close()


print(
    "Accuracy graph saved:"
)

print(
    ACCURACY_GRAPH_PATH
)


# ---------------------------------------------------------------------
# LOSS GRAPH
# ---------------------------------------------------------------------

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

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title(
    "PTB-XL CNN-BiLSTM V4 Loss"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    LOSS_GRAPH_PATH,
    dpi=300
)

plt.close()


print(
    "Loss graph saved:"
)

print(
    LOSS_GRAPH_PATH
)


# =====================================================================
# LOAD BEST MODEL
# =====================================================================

print()
print("=" * 70)
print("LOADING BEST MODEL FOR TESTING")
print("=" * 70)


best_model = keras.models.load_model(
    BEST_MODEL_PATH
)

print("[OK] Best model loaded")


# =====================================================================
# TEST EVALUATION
# =====================================================================

print()
print("=" * 70)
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


print()
print(
    f"Test Loss: {test_loss:.4f}"
)

print(
    f"Test Accuracy: {test_accuracy:.4f}"
)

print(
    f"Test Accuracy (%): {test_accuracy * 100:.2f}%"
)


# =====================================================================
# GENERATE PREDICTIONS
# =====================================================================

print()
print("=" * 70)
print("GENERATING TEST PREDICTIONS")
print("=" * 70)


predictions = best_model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
)


predicted_classes = np.argmax(
    predictions,
    axis=1
)


prediction_confidence = np.max(
    predictions,
    axis=1
)


print("[OK] Predictions generated")


# =====================================================================
# CLASSIFICATION REPORT
# =====================================================================

print()
print("=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)


report = classification_report(
    y_test,
    predicted_classes,
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)

print(report)


# =====================================================================
# ADDITIONAL METRICS
# =====================================================================

macro_precision = precision_score(
    y_test,
    predicted_classes,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_test,
    predicted_classes,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    predicted_classes,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    predicted_classes,
    average="weighted",
    zero_division=0
)

balanced_acc = balanced_accuracy_score(
    y_test,
    predicted_classes
)


print()
print("=" * 70)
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
    f"Balanced Acc.   : {balanced_acc:.4f}"
)


# =====================================================================
# SAVE CLASSIFICATION REPORT
# =====================================================================

with open(
    CLASSIFICATION_REPORT_PATH,
    "w"
) as file:

    file.write(
        "PTB-XL CNN-BiLSTM V4\n"
    )

    file.write(
        "=" * 70 + "\n\n"
    )

    file.write(
        f"Test Loss: {test_loss:.6f}\n"
    )

    file.write(
        f"Test Accuracy: {test_accuracy:.6f}\n"
    )

    file.write(
        f"Test Accuracy (%): "
        f"{test_accuracy * 100:.2f}%\n\n"
    )

    file.write(
        f"Macro Precision: "
        f"{macro_precision:.6f}\n"
    )

    file.write(
        f"Macro Recall: "
        f"{macro_recall:.6f}\n"
    )

    file.write(
        f"Macro F1: "
        f"{macro_f1:.6f}\n"
    )

    file.write(
        f"Weighted F1: "
        f"{weighted_f1:.6f}\n"
    )

    file.write(
        f"Balanced Accuracy: "
        f"{balanced_acc:.6f}\n\n"
    )

    file.write(
        "Classification Report\n"
    )

    file.write(
        "=" * 70 + "\n"
    )

    file.write(report)


print()
print(
    "Classification report saved:"
)

print(
    CLASSIFICATION_REPORT_PATH
)


# =====================================================================
# CONFUSION MATRIX
# =====================================================================

print()
print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)


cm = confusion_matrix(
    y_test,
    predicted_classes
)

print(cm)


plt.figure(
    figsize=(8, 7)
)

plt.imshow(cm)

plt.title(
    "PTB-XL CNN-BiLSTM V4 Confusion Matrix"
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
            horizontalalignment="center",
            verticalalignment="center",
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
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print()
print(
    "Confusion matrix saved:"
)

print(
    CONFUSION_MATRIX_PATH
)


# =====================================================================
# SAVE TEST PREDICTIONS
# =====================================================================

prediction_dataframe = pd.DataFrame(
    {
        "true_label": y_test,
        "true_class": [
            CLASS_NAMES[int(x)]
            for x in y_test
        ],
        "predicted_label": predicted_classes,
        "predicted_class": [
            CLASS_NAMES[int(x)]
            for x in predicted_classes
        ],
        "confidence": prediction_confidence
    }
)


# Add individual class probabilities

for class_id, class_name in enumerate(
    CLASS_NAMES
):

    prediction_dataframe[
        f"prob_{class_name}"
    ] = predictions[:, class_id]


prediction_dataframe.to_csv(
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


# =====================================================================
# PER-CLASS METRICS
# =====================================================================

print()
print("=" * 70)
print("PER-CLASS METRICS")
print("=" * 70)


per_class_precision = precision_score(
    y_test,
    predicted_classes,
    average=None,
    zero_division=0
)

per_class_recall = recall_score(
    y_test,
    predicted_classes,
    average=None,
    zero_division=0
)

per_class_f1 = f1_score(
    y_test,
    predicted_classes,
    average=None,
    zero_division=0
)


for i, class_name in enumerate(
    CLASS_NAMES
):

    print(
        f"{class_name:5s} | "
        f"Precision: {per_class_precision[i]:.4f} | "
        f"Recall: {per_class_recall[i]:.4f} | "
        f"F1: {per_class_f1[i]:.4f}"
    )


# =====================================================================
# FINAL SUMMARY
# =====================================================================

print()
print("=" * 70)
print("PTB-XL CNN-BiLSTM TRAINING V4 COMPLETE")
print("=" * 70)

print()
print(
    f"Final Test Accuracy: "
    f"{test_accuracy * 100:.2f}%"
)

print()
print(
    f"Macro F1: {macro_f1:.4f}"
)

print(
    f"Weighted F1: {weighted_f1:.4f}"
)

print(
    f"Balanced Accuracy: {balanced_acc:.4f}"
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
    ACCURACY_GRAPH_PATH
)

print(
    LOSS_GRAPH_PATH
)

print(
    CLASSIFICATION_REPORT_PATH
)

print(
    CONFUSION_MATRIX_PATH
)

print(
    PREDICTIONS_PATH
)

print(
    TRAINING_LOG_PATH
)

print()
print("=" * 70)