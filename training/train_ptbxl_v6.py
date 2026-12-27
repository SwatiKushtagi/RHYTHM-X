
"""
======================================================================
PTB-XL CNN-BiLSTM TRAINING V6
======================================================================

Purpose:
    Improved PTB-XL 5-class ECG classification.

Classes:
    0 - NORM
    1 - MI
    2 - HYP
    3 - CD
    4 - STTC

V6 improvements over V5:
    - NO oversampling
    - Uses all original training samples
    - Correct training-set normalization
    - Moderate class weighting
    - Lower learning rate
    - Small label smoothing
    - CNN + BiLSTM architecture
    - Early stopping
    - ReduceLROnPlateau
    - ROC-AUC
    - Confusion matrix
    - Per-class metrics
    - Training graphs
    - Complete CSV logging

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
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    ReduceLROnPlateau,
    EarlyStopping,
    CSVLogger
)

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize


warnings.filterwarnings("ignore")


# ======================================================================
# CONFIGURATION
# ======================================================================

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

VERSION = "v6"

NUM_CLASSES = 5
INPUT_LENGTH = 5000
NUM_LEADS = 12

BATCH_SIZE = 32
EPOCHS = 25

LEARNING_RATE = 0.0001

LABEL_SMOOTHING = 0.02

RANDOM_SEED = 42


CLASS_NAMES = [
    "NORM",
    "MI",
    "HYP",
    "CD",
    "STTC"
]


# ======================================================================
# CLASS WEIGHTS
# ======================================================================
#
# Moderate weighting.
#
# Important:
# V5 used oversampling + class weighting, which caused severe
# validation/test degradation.
#
# V6 therefore uses ONLY moderate class weights.
#
# ======================================================================

CLASS_WEIGHTS = {
    0: 0.55,   # NORM
    1: 1.20,   # MI
    2: 2.00,   # HYP
    3: 1.40,   # CD
    4: 1.20    # STTC
}


# ======================================================================
# RANDOM SEEDS
# ======================================================================

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# ======================================================================
# CREATE DIRECTORIES
# ======================================================================

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ======================================================================
# HELPER FUNCTIONS
# ======================================================================

def print_separator(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def verify_file(filename):
    path = os.path.join(DATA_DIR, filename)

    if os.path.exists(path):
        print(f"[OK] {filename}")
        return True

    print(f"[ERROR] Missing: {filename}")
    return False


# ======================================================================
# HEADER
# ======================================================================

print_separator("PTB-XL CNN-BiLSTM TRAINING V6")

print()
print("Dataset directory:")
print(DATA_DIR)

print()
print("Model directory:")
print(MODEL_DIR)

print()
print("Results directory:")
print(RESULTS_DIR)


# ======================================================================
# DATASET VERIFICATION
# ======================================================================

print_separator("DATASET VERIFICATION")

required_files = [
    "X_train.npy",
    "y_train.npy",
    "X_val.npy",
    "y_val.npy",
    "X_test.npy",
    "y_test.npy",
    "class_mapping.csv"
]

all_files_ok = True

for filename in required_files:
    if not verify_file(filename):
        all_files_ok = False


if not all_files_ok:
    raise FileNotFoundError(
        "One or more required PTB-XL processed files are missing."
    )


# ======================================================================
# LOAD DATASET
# ======================================================================

print_separator("LOADING DATASET")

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


# ======================================================================
# SHAPE VALIDATION
# ======================================================================

print_separator("SHAPE VALIDATION")

assert X_train.ndim == 3
assert X_val.ndim == 3
assert X_test.ndim == 3

assert X_train.shape[1] == INPUT_LENGTH
assert X_val.shape[1] == INPUT_LENGTH
assert X_test.shape[1] == INPUT_LENGTH

assert X_train.shape[2] == NUM_LEADS
assert X_val.shape[2] == NUM_LEADS
assert X_test.shape[2] == NUM_LEADS

assert len(X_train) == len(y_train)
assert len(X_val) == len(y_val)
assert len(X_test) == len(y_test)

print("[PASS] Input shapes")
print("[PASS] Label lengths")


# ======================================================================
# LABEL VALIDATION
# ======================================================================

print_separator("LABEL VALIDATION")

unique_labels = np.unique(y_train)

print(f"Labels found: {unique_labels}")

if not np.all(
    np.isin(
        unique_labels,
        np.arange(NUM_CLASSES)
    )
):
    raise ValueError(
        "Unexpected label values found."
    )

print("[PASS] Labels are within 0-4")


# ======================================================================
# TRAINING CLASS DISTRIBUTION
# ======================================================================

print_separator("TRAINING CLASS DISTRIBUTION")

train_counts = {}

for class_id, class_name in enumerate(CLASS_NAMES):

    count = int(
        np.sum(y_train == class_id)
    )

    train_counts[class_id] = count

    print(
        f"{class_id} - {class_name:<5}: {count}"
    )


# ======================================================================
# IMPORTANT V6 CHECK
# ======================================================================

print_separator("V6 DATASET SIZE CHECK")

print(
    f"Original training samples: {len(X_train)}"
)

print(
    f"Validation samples:        {len(X_val)}"
)

print(
    f"Test samples:              {len(X_test)}"
)

print()
print(
    "V6 uses ALL original training samples."
)

print(
    "No oversampling will be performed."
)

if len(X_train) != 12957:
    print(
        "[WARNING] Expected 12957 training samples "
        f"but found {len(X_train)}."
    )
else:
    print(
        "[PASS] Expected training sample count confirmed."
    )


# ======================================================================
# CLASS WEIGHTS
# ======================================================================

print_separator("V6 MODERATE CLASS WEIGHTS")

for class_id, class_name in enumerate(CLASS_NAMES):

    print(
        f"{class_id} - {class_name:<5}: "
        f"{CLASS_WEIGHTS[class_id]:.4f}"
    )


# ======================================================================
# NORMALIZATION
# ======================================================================

print_separator("NORMALIZING DATASETS")

print("Calculating training statistics...")


# ----------------------------------------------------------------------
# Calculate statistics ONLY from training data.
#
# Use float64 for statistics to improve numerical precision.
# ----------------------------------------------------------------------

train_mean = np.mean(
    X_train,
    dtype=np.float64
)

train_std = np.std(
    X_train,
    dtype=np.float64
)

print()
print(f"Training mean: {train_mean}")
print(f"Training std : {train_std}")


# ----------------------------------------------------------------------
# Prevent division by zero
# ----------------------------------------------------------------------

if train_std < 1e-8:
    raise ValueError(
        "Training standard deviation is too small."
    )


print()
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


# ======================================================================
# NUMERICAL VALIDATION
# ======================================================================

print_separator("NUMERICAL VALIDATION")

train_mean_after = np.mean(
    X_train,
    dtype=np.float64
)

train_std_after = np.std(
    X_train,
    dtype=np.float64
)

print(
    f"Train mean after normalization: "
    f"{train_mean_after}"
)

print(
    f"Train std after normalization : "
    f"{train_std_after}"
)


if not np.isfinite(X_train).all():
    raise ValueError(
        "NaN/Inf values detected in X_train."
    )

if not np.isfinite(X_val).all():
    raise ValueError(
        "NaN/Inf values detected in X_val."
    )

if not np.isfinite(X_test).all():
    raise ValueError(
        "NaN/Inf values detected in X_test."
    )

print("[PASS] No NaN/Inf values")


# ======================================================================
# CREATE SAMPLE WEIGHTS
# ======================================================================

print_separator("CREATING SAMPLE WEIGHTS")

sample_weights_train = np.array(
    [
        CLASS_WEIGHTS[int(label)]
        for label in y_train
    ],
    dtype=np.float32
)

sample_weights_val = np.ones(
    len(y_val),
    dtype=np.float32
)

sample_weights_test = np.ones(
    len(y_test),
    dtype=np.float32
)


print("[OK] Training sample weights created")

print(
    f"Minimum training weight: "
    f"{sample_weights_train.min()}"
)

print(
    f"Maximum training weight: "
    f"{sample_weights_train.max()}"
)


# ======================================================================
# ONE-HOT LABELS
# ======================================================================

print_separator("CREATING ONE-HOT LABELS")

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
    f"Train labels:      {y_train_cat.shape}"
)

print(
    f"Validation labels: {y_val_cat.shape}"
)

print(
    f"Test labels:       {y_test_cat.shape}"
)


# ======================================================================
# DATA PIPELINES
# ======================================================================

print_separator("CREATING DATA PIPELINES")


train_dataset = tf.data.Dataset.from_tensor_slices(
    (
        X_train.astype(np.float32),
        y_train_cat.astype(np.float32),
        sample_weights_train
    )
)

train_dataset = train_dataset.shuffle(
    buffer_size=len(X_train),
    seed=RANDOM_SEED,
    reshuffle_each_iteration=True
)

train_dataset = train_dataset.batch(
    BATCH_SIZE
)

train_dataset = train_dataset.prefetch(
    tf.data.AUTOTUNE
)


val_dataset = tf.data.Dataset.from_tensor_slices(
    (
        X_val.astype(np.float32),
        y_val_cat.astype(np.float32),
        sample_weights_val
    )
)

val_dataset = val_dataset.batch(
    BATCH_SIZE
)

val_dataset = val_dataset.prefetch(
    tf.data.AUTOTUNE
)


test_dataset = tf.data.Dataset.from_tensor_slices(
    (
        X_test.astype(np.float32),
        y_test_cat.astype(np.float32),
        sample_weights_test
    )
)

test_dataset = test_dataset.batch(
    BATCH_SIZE
)

test_dataset = test_dataset.prefetch(
    tf.data.AUTOTUNE
)


print("[OK] Training pipeline")
print("[OK] Validation pipeline")
print("[OK] Test pipeline")


# ======================================================================
# TEST DATA PIPELINE
# ======================================================================

print_separator("TESTING DATA PIPELINE")

for batch_x, batch_y, batch_w in train_dataset.take(1):

    print(
        f"Batch ECG shape:    {batch_x.shape}"
    )

    print(
        f"Batch labels shape: {batch_y.shape}"
    )

    print(
        f"Batch weights shape:{batch_w.shape}"
    )

print("[PASS] Data pipeline test")


# ======================================================================
# BUILD MODEL
# ======================================================================

print_separator("BUILDING CNN-BiLSTM MODEL V6")


def build_model():

    inputs = Input(
        shape=(INPUT_LENGTH, NUM_LEADS),
        name="ecg_input"
    )

    # --------------------------------------------------------------
    # CNN BLOCK 1
    # --------------------------------------------------------------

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
        0.15,
        name="dropout_cnn1"
    )(x)


    # --------------------------------------------------------------
    # CNN BLOCK 2
    # --------------------------------------------------------------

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
        0.15,
        name="dropout_cnn2"
    )(x)


    # --------------------------------------------------------------
    # CNN BLOCK 3
    # --------------------------------------------------------------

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
        0.20,
        name="dropout_cnn3"
    )(x)


    # --------------------------------------------------------------
    # CNN BLOCK 4
    # --------------------------------------------------------------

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


    # --------------------------------------------------------------
    # BiLSTM
    # --------------------------------------------------------------

    x = Bidirectional(
        LSTM(
            units=64,
            return_sequences=True,
            dropout=0.15,
            recurrent_dropout=0.0
        ),
        name="bilstm"
    )(x)


    # --------------------------------------------------------------
    # GLOBAL POOLING
    # --------------------------------------------------------------

    x = GlobalAveragePooling1D(
        name="global_average_pooling"
    )(x)


    # --------------------------------------------------------------
    # DENSE
    # --------------------------------------------------------------

    x = Dense(
        128,
        activation="relu",
        name="dense1"
    )(x)

    x = BatchNormalization(
        name="dense_bn"
    )(x)

    x = Dropout(
        0.35,
        name="dropout"
    )(x)


    # --------------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------------

    outputs = Dense(
        NUM_CLASSES,
        activation="softmax",
        name="prediction"
    )(x)


    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="PTBXL_CNN_BiLSTM_V6"
    )

    return model


model = build_model()

model.summary()


# ======================================================================
# COMPILE MODEL
# ======================================================================

print_separator("COMPILING MODEL")

loss_function = CategoricalCrossentropy(
    label_smoothing=LABEL_SMOOTHING
)


optimizer = Adam(
    learning_rate=LEARNING_RATE,
    clipnorm=1.0
)


model.compile(
    optimizer=optimizer,
    loss=loss_function,
    metrics=[
        "accuracy"
    ]
)


print(
    f"Learning rate: {LEARNING_RATE}"
)

print(
    f"Label smoothing: {LABEL_SMOOTHING}"
)

print(
    "[OK] Model compiled"
)


# ======================================================================
# CALLBACK PATHS
# ======================================================================

best_model_path = os.path.join(
    MODEL_DIR,
    "ptbxl_cnn_bilstm_best_v6.keras"
)

final_model_path = os.path.join(
    MODEL_DIR,
    "ptbxl_cnn_bilstm_final_v6.keras"
)

history_path = os.path.join(
    RESULTS_DIR,
    "training_history_v6.json"
)

accuracy_plot_path = os.path.join(
    RESULTS_DIR,
    "accuracy_v6.png"
)

loss_plot_path = os.path.join(
    RESULTS_DIR,
    "loss_v6.png"
)

classification_report_path = os.path.join(
    RESULTS_DIR,
    "classification_report_v6.txt"
)

confusion_matrix_path = os.path.join(
    RESULTS_DIR,
    "confusion_matrix_v6.png"
)

predictions_path = os.path.join(
    RESULTS_DIR,
    "test_predictions_v6.csv"
)

training_log_path = os.path.join(
    RESULTS_DIR,
    "training_log_v6.csv"
)

roc_curve_path = os.path.join(
    RESULTS_DIR,
    "roc_curve_v6.png"
)

per_class_metrics_path = os.path.join(
    RESULTS_DIR,
    "per_class_metrics_v6.csv"
)


# ======================================================================
# CALLBACKS
# ======================================================================

print_separator("CONFIGURING CALLBACKS")


checkpoint = ModelCheckpoint(
    filepath=best_model_path,
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
    verbose=1
)


reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)


early_stopping = EarlyStopping(
    monitor="val_accuracy",
    mode="max",
    patience=7,
    restore_best_weights=True,
    verbose=1
)


csv_logger = CSVLogger(
    training_log_path,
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


# ======================================================================
# TRAINING
# ======================================================================

print_separator("STARTING PTB-XL TRAINING V6")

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


# ======================================================================
# SAVE FINAL MODEL
# ======================================================================

print_separator("SAVING MODELS")


model.save(
    final_model_path
)

print()
print("Final model saved:")
print(final_model_path)


# ======================================================================
# SAVE TRAINING HISTORY
# ======================================================================

history_dict = {
    key: [
        float(value)
        for value in values
    ]
    for key, values in history.history.items()
}


with open(
    history_path,
    "w"
) as f:

    json.dump(
        history_dict,
        f,
        indent=4
    )


print()
print("Training history saved:")
print(history_path)


# ======================================================================
# TRAINING ACCURACY GRAPH
# ======================================================================

print_separator("SAVING TRAINING GRAPHS")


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
plt.title("PTB-XL CNN-BiLSTM V6 Accuracy")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    accuracy_plot_path,
    dpi=300
)

plt.close()


print(
    "Accuracy graph saved:"
)

print(
    accuracy_plot_path
)


# ======================================================================
# TRAINING LOSS GRAPH
# ======================================================================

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
plt.title("PTB-XL CNN-BiLSTM V6 Loss")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    loss_plot_path,
    dpi=300
)

plt.close()


print(
    "Loss graph saved:"
)

print(
    loss_plot_path
)


# ======================================================================
# LOAD BEST MODEL
# ======================================================================

print_separator("LOADING BEST MODEL FOR TESTING")


best_model = tf.keras.models.load_model(
    best_model_path
)

print("[OK] Best model loaded")


# ======================================================================
# TEST EVALUATION
# ======================================================================

print_separator("EVALUATING ON TEST DATA")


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


# ======================================================================
# PREDICTIONS
# ======================================================================

print_separator("GENERATING TEST PREDICTIONS")


prediction_probabilities = best_model.predict(
    X_test.astype(np.float32),
    batch_size=BATCH_SIZE,
    verbose=1
)


predicted_labels = np.argmax(
    prediction_probabilities,
    axis=1
)


print("[OK] Predictions generated")


# ======================================================================
# CLASSIFICATION REPORT
# ======================================================================

print_separator("CLASSIFICATION REPORT")


report = classification_report(
    y_test,
    predicted_labels,
    target_names=CLASS_NAMES,
    digits=4
)


print(report)


with open(
    classification_report_path,
    "w"
) as f:

    f.write(report)


print(
    "Classification report saved:"
)

print(
    classification_report_path
)


# ======================================================================
# ADDITIONAL METRICS
# ======================================================================

print_separator("ADDITIONAL METRICS")


report_dict = classification_report(
    y_test,
    predicted_labels,
    target_names=CLASS_NAMES,
    output_dict=True
)


macro_precision = report_dict["macro avg"]["precision"]
macro_recall = report_dict["macro avg"]["recall"]
macro_f1 = report_dict["macro avg"]["f1-score"]

weighted_f1 = report_dict["weighted avg"]["f1-score"]


balanced_accuracy = balanced_accuracy_score(
    y_test,
    predicted_labels
)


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


# ======================================================================
# CONFUSION MATRIX
# ======================================================================

print_separator("CONFUSION MATRIX")


cm = confusion_matrix(
    y_test,
    predicted_labels
)


print(cm)


plt.figure(
    figsize=(8, 7)
)

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "PTB-XL CNN-BiLSTM V6 Confusion Matrix"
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
            color="white" if cm[i, j] > threshold else "black"
        )


plt.ylabel("True Label")
plt.xlabel("Predicted Label")

plt.tight_layout()

plt.savefig(
    confusion_matrix_path,
    dpi=300
)

plt.close()


print()
print(
    "Confusion matrix saved:"
)

print(
    confusion_matrix_path
)


# ======================================================================
# TEST PREDICTIONS CSV
# ======================================================================

print_separator("SAVING TEST PREDICTIONS")


prediction_df = pd.DataFrame({
    "true_label": y_test,
    "predicted_label": predicted_labels,
    "true_class": [
        CLASS_NAMES[int(x)]
        for x in y_test
    ],
    "predicted_class": [
        CLASS_NAMES[int(x)]
        for x in predicted_labels
    ]
})


for class_id, class_name in enumerate(CLASS_NAMES):

    prediction_df[
        f"prob_{class_name}"
    ] = prediction_probabilities[:, class_id]


prediction_df.to_csv(
    predictions_path,
    index=False
)


print(
    "Test predictions saved:"
)

print(
    predictions_path
)


# ======================================================================
# PER-CLASS METRICS
# ======================================================================

print_separator("PER-CLASS METRICS")


per_class_rows = []


for class_id, class_name in enumerate(CLASS_NAMES):

    precision = report_dict[
        class_name
    ]["precision"]

    recall = report_dict[
        class_name
    ]["recall"]

    f1 = report_dict[
        class_name
    ]["f1-score"]

    support = report_dict[
        class_name
    ]["support"]


    print(
        f"{class_name:<5} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )


    per_class_rows.append({
        "class": class_name,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "support": support
    })


per_class_df = pd.DataFrame(
    per_class_rows
)


per_class_df.to_csv(
    per_class_metrics_path,
    index=False
)


print()
print(
    "Per-class metrics saved:"
)

print(
    per_class_metrics_path
)


# ======================================================================
# ROC CURVE
# ======================================================================

print_separator("GENERATING ROC CURVE")


y_test_binary = label_binarize(
    y_test,
    classes=np.arange(NUM_CLASSES)
)


plt.figure(
    figsize=(10, 8)
)


roc_auc_values = {}


for class_id, class_name in enumerate(CLASS_NAMES):

    fpr, tpr, _ = roc_curve(
        y_test_binary[:, class_id],
        prediction_probabilities[:, class_id]
    )

    class_auc = auc(
        fpr,
        tpr
    )

    roc_auc_values[class_name] = class_auc


    plt.plot(
        fpr,
        tpr,
        label=f"{class_name} (AUC = {class_auc:.4f})"
    )


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)


plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "PTB-XL CNN-BiLSTM V6 ROC Curve"
)

plt.legend(
    loc="lower right"
)

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    roc_curve_path,
    dpi=300
)

plt.close()


print(
    "ROC curve saved:"
)

print(
    roc_curve_path
)


# ======================================================================
# ROC-AUC VALUES
# ======================================================================

print()
print("Per-class ROC-AUC:")

for class_name in CLASS_NAMES:

    print(
        f"{class_name:<5}: "
        f"{roc_auc_values[class_name]:.4f}"
    )


# ======================================================================
# SAVE SUMMARY JSON
# ======================================================================

summary_path = os.path.join(
    RESULTS_DIR,
    "evaluation_summary_v6.json"
)


evaluation_summary = {
    "version": VERSION,
    "test_loss": test_loss,
    "test_accuracy": test_accuracy,
    "test_accuracy_percent": test_accuracy * 100,
    "macro_precision": float(macro_precision),
    "macro_recall": float(macro_recall),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "balanced_accuracy": float(balanced_accuracy),
    "roc_auc": {
        key: float(value)
        for key, value in roc_auc_values.items()
    },
    "class_weights": {
        CLASS_NAMES[key]: float(value)
        for key, value in CLASS_WEIGHTS.items()
    },
    "training_samples": int(len(X_train)),
    "validation_samples": int(len(X_val)),
    "test_samples": int(len(X_test)),
    "epochs_completed": len(
        history.history["loss"]
    )
}


with open(
    summary_path,
    "w"
) as f:

    json.dump(
        evaluation_summary,
        f,
        indent=4
    )


print()
print(
    "Evaluation summary saved:"
)

print(
    summary_path
)


# ======================================================================
# FINAL SUMMARY
# ======================================================================

print_separator("PTB-XL CNN-BiLSTM TRAINING V6 COMPLETE")


print()
print(
    f"Final Test Accuracy: "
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
    accuracy_plot_path
)

print(
    loss_plot_path
)

print(
    classification_report_path
)

print(
    confusion_matrix_path
)

print(
    predictions_path
)

print(
    training_log_path
)

print(
    roc_curve_path
)

print(
    per_class_metrics_path
)

print(
    summary_path
)


print()
print("=" * 70)
print("V6 FINISHED SUCCESSFULLY")
print("=" * 70)
