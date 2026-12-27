import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input,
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
    EarlyStopping,
    ReduceLROnPlateau,
    CSVLogger
)

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ================================================================
# REPRODUCIBILITY
# ================================================================

SEED = 42

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ================================================================
# PATHS
# ================================================================

BASE_DIR = r"dataset_analysis\ptb\preprocessed"
MODEL_DIR = r"models"

os.makedirs(MODEL_DIR, exist_ok=True)

X_PATH = os.path.join(BASE_DIR, "X_ptb_normalized.npy")
Y_PATH = os.path.join(BASE_DIR, "y_ptb_final.npy")

TRAIN_META = os.path.join(BASE_DIR, "train_metadata.csv")
VAL_META = os.path.join(BASE_DIR, "val_metadata.csv")
TEST_META = os.path.join(BASE_DIR, "test_metadata.csv")

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ptb_cnn_bilstm_v5_best.keras"
)

HISTORY_PATH = os.path.join(
    MODEL_DIR,
    "ptb_training_history_v5.csv"
)

PREDICTIONS_PATH = os.path.join(
    MODEL_DIR,
    "ptb_predictions_v5.csv"
)

METRICS_PATH = os.path.join(
    MODEL_DIR,
    "ptb_v5_metrics.csv"
)


# ================================================================
# 3 CLASS DEFINITION
# ================================================================

CLASS_NAMES = {
    0: "Sinus Rhythm",
    1: "Myocardial Infarction",
    2: "Other Cardiac Abnormality"
}

ORIGINAL_TO_NEW = {
    0: 0,   # Sinus Rhythm
    1: 1,   # Myocardial Infarction
    3: 2    # Other Cardiac Abnormality
}

REMOVED_CLASS = 2
REMOVED_CLASS_NAME = "Coronary Artery Disease"

NUM_CLASSES = 3


# ================================================================
# HEADER
# ================================================================

print("=" * 75)
print("PTB CNN-BiLSTM V5 TRAINING")
print("3-CLASS MODEL")
print("=" * 75)

print("\nClasses used:")
for i, name in CLASS_NAMES.items():
    print(f"{i} - {name}")

print(f"\nRemoved class:")
print(f"{REMOVED_CLASS} - {REMOVED_CLASS_NAME}")


# ================================================================
# LOAD DATA
# ================================================================

print("\n" + "=" * 75)
print("LOADING ECG ARRAYS")
print("=" * 75)

X = np.load(X_PATH)
y_original = np.load(Y_PATH)

print("Original X shape:", X.shape)
print("Original y shape:", y_original.shape)

print("\nOriginal label distribution:")

unique_original, counts_original = np.unique(
    y_original,
    return_counts=True
)

for label, count in zip(unique_original, counts_original):

    if label == 0:
        name = "Sinus Rhythm"

    elif label == 1:
        name = "Myocardial Infarction"

    elif label == 2:
        name = "Coronary Artery Disease"

    elif label == 3:
        name = "Other Cardiac Abnormality"

    else:
        name = "Unknown"

    print(f"{label} - {name}: {count}")


# ================================================================
# REMOVE CAD
# ================================================================

print("\n" + "=" * 75)
print("REMOVING CAD CLASS")
print("=" * 75)

keep_mask = y_original != REMOVED_CLASS

X = X[keep_mask]
y_original = y_original[keep_mask]

print("X after CAD removal:", X.shape)
print("y after CAD removal:", y_original.shape)


# ================================================================
# REMAP LABELS
# ================================================================

print("\n" + "=" * 75)
print("REMAPPING LABELS")
print("=" * 75)

y = np.array(
    [ORIGINAL_TO_NEW[int(label)] for label in y_original],
    dtype=np.int32
)

print("New label distribution:")

unique_new, counts_new = np.unique(
    y,
    return_counts=True
)

for label, count in zip(unique_new, counts_new):
    print(f"{label} - {CLASS_NAMES[int(label)]}: {count}")


# ================================================================
# LOAD METADATA
# ================================================================

print("\n" + "=" * 75)
print("LOADING TRAIN / VALIDATION / TEST METADATA")
print("=" * 75)

train_meta = pd.read_csv(TRAIN_META)
val_meta = pd.read_csv(VAL_META)
test_meta = pd.read_csv(TEST_META)

print("Original splits:")
print("Train:", len(train_meta))
print("Validation:", len(val_meta))
print("Test:", len(test_meta))


# ================================================================
# REMOVE CAD FROM METADATA
# ================================================================

train_meta = train_meta[
    train_meta["class_id"] != REMOVED_CLASS
].copy()

val_meta = val_meta[
    val_meta["class_id"] != REMOVED_CLASS
].copy()

test_meta = test_meta[
    test_meta["class_id"] != REMOVED_CLASS
].copy()


# ================================================================
# REMAP METADATA LABELS
# ================================================================

train_meta["new_class_id"] = train_meta["class_id"].map(
    ORIGINAL_TO_NEW
)

val_meta["new_class_id"] = val_meta["class_id"].map(
    ORIGINAL_TO_NEW
)

test_meta["new_class_id"] = test_meta["class_id"].map(
    ORIGINAL_TO_NEW
)


# ================================================================
# SPLIT RECORDS
# ================================================================

train_records = set(train_meta["record"])
val_records = set(val_meta["record"])
test_records = set(test_meta["record"])

print("\n3-class splits:")
print("Train:", len(train_meta))
print("Validation:", len(val_meta))
print("Test:", len(test_meta))

print("\nSplit overlap:")
print("Train-Val:", len(train_records & val_records))
print("Train-Test:", len(train_records & test_records))
print("Val-Test:", len(val_records & test_records))


# ================================================================
# VERIFY TOTAL
# ================================================================

total_unique = (
    len(train_records | val_records | test_records)
)

print("Total unique records:", total_unique)

# ================================================================
# CREATE RECORD -> ORIGINAL INDEX MAPPING
# ================================================================

processed_records_path = os.path.join(
    BASE_DIR,
    "ptb_processed_records.csv"
)

processed_df = pd.read_csv(
    processed_records_path
)

original_record_to_index = {
    record: index
    for index, record in enumerate(
        processed_df["record"].tolist()
    )
}


# ================================================================
# CREATE ORIGINAL INDICES FOR EACH SPLIT
# ================================================================

train_original_indices = np.array(
    [
        original_record_to_index[r]
        for r in train_meta["record"]
        if r in original_record_to_index
    ],
    dtype=np.int32
)

val_original_indices = np.array(
    [
        original_record_to_index[r]
        for r in val_meta["record"]
        if r in original_record_to_index
    ],
    dtype=np.int32
)

test_original_indices = np.array(
    [
        original_record_to_index[r]
        for r in test_meta["record"]
        if r in original_record_to_index
    ],
    dtype=np.int32
)


# ================================================================
# CONVERT ORIGINAL INDICES TO INDICES AFTER CAD REMOVAL
# ================================================================

# Keep track of the original record indices that survived
# the CAD removal.

kept_original_indices = np.where(
    keep_mask
)[0]


original_to_filtered_index = {
    int(original_index): int(filtered_index)
    for filtered_index, original_index
    in enumerate(kept_original_indices)
}


# ================================================================
# FINAL FILTERED INDICES
# ================================================================

train_indices = np.array(
    [
        original_to_filtered_index[i]
        for i in train_original_indices
        if i in original_to_filtered_index
    ],
    dtype=np.int32
)

val_indices = np.array(
    [
        original_to_filtered_index[i]
        for i in val_original_indices
        if i in original_to_filtered_index
    ],
    dtype=np.int32
)

test_indices = np.array(
    [
        original_to_filtered_index[i]
        for i in test_original_indices
        if i in original_to_filtered_index
    ],
    dtype=np.int32
)


# ================================================================
# VERIFY INDICES
# ================================================================

print("\nFiltered split indices:")

print(
    "Train indices:",
    len(train_indices)
)

print(
    "Validation indices:",
    len(val_indices)
)

print(
    "Test indices:",
    len(test_indices)
)

print(
    "Maximum filtered index:",
    max(
        train_indices.max(),
        val_indices.max(),
        test_indices.max()
    )
)

print(
    "Filtered X samples:",
    len(X)
)

assert train_indices.max() < len(X)
assert val_indices.max() < len(X)
assert test_indices.max() < len(X)

assert len(train_indices) == len(train_meta)
assert len(val_indices) == len(val_meta)
assert len(test_indices) == len(test_meta)
# ================================================================
# SORT INDICES
# ================================================================

train_indices = np.array(train_indices, dtype=np.int32)
val_indices = np.array(val_indices, dtype=np.int32)
test_indices = np.array(test_indices, dtype=np.int32)


# ================================================================
# EXTRACT DATA
# ================================================================

X_train = X[train_indices]
X_val = X[val_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_val = y[val_indices]
y_test = y[test_indices]


print("\n" + "=" * 75)
print("DATA SPLIT SHAPES")
print("=" * 75)

print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_val:", y_val.shape)
print("y_test:", y_test.shape)


# ================================================================
# VERIFY LABELS
# ================================================================

print("\n" + "=" * 75)
print("TRAINING DISTRIBUTION")
print("=" * 75)

for label in range(NUM_CLASSES):

    count = np.sum(y_train == label)

    print(
        f"{label} - {CLASS_NAMES[label]}: {count}"
    )


print("\nValidation distribution:")

for label in range(NUM_CLASSES):

    count = np.sum(y_val == label)

    print(
        f"{label} - {CLASS_NAMES[label]}: {count}"
    )


print("\nTest distribution:")

for label in range(NUM_CLASSES):

    count = np.sum(y_test == label)

    print(
        f"{label} - {CLASS_NAMES[label]}: {count}"
    )


# ================================================================
# TRANSPOSE
# ================================================================

print("\n" + "=" * 75)
print("TRANSFORMING ECG DATA")
print("=" * 75)

print("Before transpose:")
print("X_train:", X_train.shape)

X_train = np.transpose(
    X_train,
    (0, 2, 1)
)

X_val = np.transpose(
    X_val,
    (0, 2, 1)
)

X_test = np.transpose(
    X_test,
    (0, 2, 1)
)

print("\nAfter transpose:")
print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("X_test:", X_test.shape)


# ================================================================
# SANITY CHECK
# ================================================================

print("\n" + "=" * 75)
print("DATA SANITY CHECK")
print("=" * 75)

print("Train NaN:", np.isnan(X_train).sum())
print("Validation NaN:", np.isnan(X_val).sum())
print("Test NaN:", np.isnan(X_test).sum())

print("Train Inf:", np.isinf(X_train).sum())
print("Validation Inf:", np.isinf(X_val).sum())
print("Test Inf:", np.isinf(X_test).sum())


# ================================================================
# CLASS WEIGHTS
# ================================================================

print("\n" + "=" * 75)
print("CALCULATING CLASS WEIGHTS")
print("=" * 75)

classes = np.arange(NUM_CLASSES)

raw_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(label): float(weight)
    for label, weight in zip(classes, raw_weights)
}

for label in classes:
    print(
        f"{label} - {CLASS_NAMES[label]}: "
        f"{class_weights[label]:.4f}"
    )


# ================================================================
# MODERATE EXTREME WEIGHTS
# ================================================================

print("\nModerated class weights:")

moderated_weights = {}

for label in classes:

    weight = class_weights[label]

    # Square-root moderation
    moderated = np.sqrt(weight)

    moderated_weights[int(label)] = float(
        moderated
    )

    print(
        f"{label} - {CLASS_NAMES[label]}: "
        f"{moderated:.4f}"
    )


# ================================================================
# DATA AUGMENTATION
# ================================================================

print("\n" + "=" * 75)
print("CREATING AUGMENTED TRAINING DATA")
print("=" * 75)


def augment_ecg_batch(X_data, y_data, seed=42):

    rng = np.random.default_rng(seed)

    X_augmented = X_data.copy()

    # ------------------------------------------------------------
    # Small Gaussian noise
    # ------------------------------------------------------------

    noise = rng.normal(
        loc=0.0,
        scale=0.015,
        size=X_augmented.shape
    ).astype(np.float32)

    X_augmented = (
        X_augmented + noise
    ).astype(np.float32)

    # ------------------------------------------------------------
    # Small amplitude scaling
    # ------------------------------------------------------------

    scales = rng.uniform(
        0.95,
        1.05,
        size=(X_augmented.shape[0], 1, 1)
    ).astype(np.float32)

    X_augmented = (
        X_augmented * scales
    ).astype(np.float32)

    return X_augmented, y_data.copy()


X_train_aug, y_train_aug = augment_ecg_batch(
    X_train,
    y_train,
    seed=SEED
)

print("Original training samples:", len(X_train))
print("Augmented samples:", len(X_train_aug))


# ================================================================
# COMBINE ORIGINAL + AUGMENTED
# ================================================================

X_train_final = np.concatenate(
    [
        X_train,
        X_train_aug
    ],
    axis=0
)

y_train_final = np.concatenate(
    [
        y_train,
        y_train_aug
    ],
    axis=0
)

print(
    "Final training samples:",
    len(X_train_final)
)


# ================================================================
# SHUFFLE TRAINING DATA
# ================================================================

rng = np.random.default_rng(SEED)

shuffle_indices = rng.permutation(
    len(X_train_final)
)

X_train_final = X_train_final[
    shuffle_indices
]

y_train_final = y_train_final[
    shuffle_indices
]


# ================================================================
# MODEL
# ================================================================

print("\n" + "=" * 75)
print("BUILDING V5 MODEL")
print("=" * 75)


input_layer = Input(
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
    activation="relu"
)(input_layer)

x = BatchNormalization()(x)

x = MaxPooling1D(
    pool_size=2
)(x)

x = Dropout(
    0.20
)(x)


# ---------------------------------------------------------------
# CNN BLOCK 2
# ---------------------------------------------------------------

x = Conv1D(
    filters=64,
    kernel_size=7,
    padding="same",
    activation="relu"
)(x)

x = BatchNormalization()(x)

x = MaxPooling1D(
    pool_size=2
)(x)

x = Dropout(
    0.25
)(x)


# ---------------------------------------------------------------
# CNN BLOCK 3
# ---------------------------------------------------------------

x = Conv1D(
    filters=128,
    kernel_size=5,
    padding="same",
    activation="relu"
)(x)

x = BatchNormalization()(x)

x = MaxPooling1D(
    pool_size=2
)(x)

x = Dropout(
    0.30
)(x)


# ---------------------------------------------------------------
# CNN BLOCK 4
# ---------------------------------------------------------------

x = Conv1D(
    filters=128,
    kernel_size=5,
    padding="same",
    activation="relu"
)(x)

x = BatchNormalization()(x)

x = MaxPooling1D(
    pool_size=2
)(x)

x = Dropout(
    0.30
)(x)


# ---------------------------------------------------------------
# BiLSTM BLOCK 1
# ---------------------------------------------------------------

x = Bidirectional(
    LSTM(
        64,
        return_sequences=True,
        dropout=0.20
    )
)(x)


# ---------------------------------------------------------------
# BiLSTM BLOCK 2
# ---------------------------------------------------------------

x = Bidirectional(
    LSTM(
        32,
        return_sequences=True,
        dropout=0.20
    )
)(x)


# ---------------------------------------------------------------
# GLOBAL POOLING
# ---------------------------------------------------------------

x = GlobalAveragePooling1D()(x)


# ---------------------------------------------------------------
# DENSE
# ---------------------------------------------------------------

x = Dense(
    64,
    activation="relu"
)(x)

x = Dropout(
    0.40
)(x)


# ---------------------------------------------------------------
# 3 CLASS OUTPUT
# ---------------------------------------------------------------

output_layer = Dense(
    NUM_CLASSES,
    activation="softmax",
    name="prediction"
)(x)


model = Model(
    inputs=input_layer,
    outputs=output_layer,
    name="PTB_CNN_BiLSTM_V5"
)


# ================================================================
# COMPILE
# ================================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=5e-5
    ),
    loss="sparse_categorical_crossentropy",
    metrics=[
        "accuracy"
    ]
)


print("\nModel summary:")
model.summary()


# ================================================================
# CALLBACKS
# ================================================================

checkpoint = ModelCheckpoint(
    BEST_MODEL_PATH,
    monitor="val_loss",
    mode="min",
    save_best_only=True,
    verbose=1
)


early_stopping = EarlyStopping(
    monitor="val_loss",
    mode="min",
    patience=12,
    restore_best_weights=True,
    verbose=1
)


reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    mode="min",
    factor=0.5,
    patience=4,
    min_lr=1e-7,
    verbose=1
)


csv_logger = CSVLogger(
    HISTORY_PATH,
    append=False
)


# ================================================================
# TRAINING
# ================================================================

print("\n" + "=" * 75)
print("STARTING V5 TRAINING")
print("=" * 75)

history = model.fit(
    X_train_final,
    y_train_final,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=60,

    batch_size=16,

    class_weight=moderated_weights,

    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr,
        csv_logger
    ],

    shuffle=True,

    verbose=1
)


# ================================================================
# SAVE TRAINING HISTORY
# ================================================================

history_df = pd.DataFrame(
    history.history
)

history_df.to_csv(
    HISTORY_PATH,
    index=False
)

print(
    "\nTraining history saved:",
    HISTORY_PATH
)


# ================================================================
# LOAD BEST MODEL
# ================================================================

print("\n" + "=" * 75)
print("LOADING BEST V5 MODEL")
print("=" * 75)

best_model = tf.keras.models.load_model(
    BEST_MODEL_PATH
)


# ================================================================
# TEST
# ================================================================

print("\n" + "=" * 75)
print("TESTING BEST V5 MODEL")
print("=" * 75)

test_loss, test_accuracy = best_model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\nTest Loss:")
print(test_loss)

print("\nTest Accuracy:")
print(test_accuracy)


# ================================================================
# PREDICTIONS
# ================================================================

print("\n" + "=" * 75)
print("GENERATING TEST PREDICTIONS")
print("=" * 75)

probabilities = best_model.predict(
    X_test,
    verbose=1
)

y_pred = np.argmax(
    probabilities,
    axis=1
)


# ================================================================
# PREDICTION DISTRIBUTION
# ================================================================

print("\n" + "=" * 75)
print("PREDICTION DISTRIBUTION")
print("=" * 75)

for label in range(NUM_CLASSES):

    count = np.sum(
        y_pred == label
    )

    print(
        f"{CLASS_NAMES[label]:35s} {count}"
    )


# ================================================================
# TRUE DISTRIBUTION
# ================================================================

print("\n" + "=" * 75)
print("TRUE TEST DISTRIBUTION")
print("=" * 75)

for label in range(NUM_CLASSES):

    count = np.sum(
        y_test == label
    )

    print(
        f"{CLASS_NAMES[label]:35s} {count}"
    )


# ================================================================
# BASIC METRICS
# ================================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    y_pred
)

macro_precision = precision_score(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    average="weighted",
    zero_division=0
)


# ================================================================
# DETAILED EVALUATION
# ================================================================

print("\n" + "=" * 75)
print("V5 DETAILED EVALUATION")
print("=" * 75)

print("\nBasic Metrics")
print("-" * 75)

print(
    f"Accuracy          : {accuracy:.4f}"
)

print(
    f"Balanced Accuracy : {balanced_accuracy:.4f}"
)

print(
    f"Macro Precision   : {macro_precision:.4f}"
)

print(
    f"Macro Recall      : {macro_recall:.4f}"
)

print(
    f"Macro F1          : {macro_f1:.4f}"
)

print(
    f"Weighted F1       : {weighted_f1:.4f}"
)


# ================================================================
# CLASSIFICATION REPORT
# ================================================================

print("\n" + "=" * 75)
print("CLASSIFICATION REPORT")
print("=" * 75)

report = classification_report(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    target_names=[
        CLASS_NAMES[i]
        for i in range(NUM_CLASSES)
    ],
    digits=4,
    zero_division=0
)

print(report)


# ================================================================
# CONFUSION MATRIX
# ================================================================

print("\n" + "=" * 75)
print("CONFUSION MATRIX")
print("=" * 75)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES))
)

print(cm)

print("\nRows = True Class")
print("Columns = Predicted Class")

print("\nClass mapping:")

for i in range(NUM_CLASSES):

    print(
        f"{i} = {CLASS_NAMES[i]}"
    )


# ================================================================
# PER CLASS ACCURACY
# ================================================================

print("\n" + "=" * 75)
print("PER-CLASS ACCURACY")
print("=" * 75)

for label in range(NUM_CLASSES):

    mask = y_test == label

    total = np.sum(mask)

    correct = np.sum(
        y_pred[mask] == label
    )

    if total > 0:
        class_accuracy = (
            correct / total
        )
    else:
        class_accuracy = 0.0

    print(
        f"{CLASS_NAMES[label]:35s} "
        f"{class_accuracy:.4f} "
        f"({correct}/{total})"
    )


# ================================================================
# PREDICTION CSV
# ================================================================

print("\n" + "=" * 75)
print("SAVING PREDICTIONS")
print("=" * 75)

prediction_records = []

test_record_list = test_meta["record"].tolist()

for i in range(len(test_indices)):

    record = test_record_list[i]

    true_label = int(
        y_test[i]
    )

    predicted_label = int(
        y_pred[i]
    )

    row = {
        "record": record,

        "true_class": true_label,

        "true_class_name":
            CLASS_NAMES[true_label],

        "predicted_class":
            predicted_label,

        "predicted_class_name":
            CLASS_NAMES[predicted_label],

        "prob_sinus_rhythm":
            float(probabilities[i][0]),

        "prob_myocardial_infarction":
            float(probabilities[i][1]),

        "prob_other_cardiac_abnormality":
            float(probabilities[i][2]),

        "correct":
            bool(
                true_label ==
                predicted_label
            )
    }

    prediction_records.append(row)


predictions_df = pd.DataFrame(
    prediction_records
)

predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)

print(
    "Predictions saved:",
    PREDICTIONS_PATH
)

# ================================================================
# SAVE METRICS
# ================================================================

metrics = {

    "accuracy":
        accuracy,

    "balanced_accuracy":
        balanced_accuracy,

    "macro_precision":
        macro_precision,

    "macro_recall":
        macro_recall,

    "macro_f1":
        macro_f1,

    "weighted_f1":
        weighted_f1,

    "test_loss":
        test_loss,

    "test_samples":
        len(y_test),

    "num_classes":
        NUM_CLASSES
}


metrics_df = pd.DataFrame(
    [metrics]
)

metrics_df.to_csv(
    METRICS_PATH,
    index=False
)

print(
    "Metrics saved:",
    METRICS_PATH
)


# ================================================================
# FINAL SUMMARY
# ================================================================

correct_predictions = np.sum(
    y_test == y_pred
)

incorrect_predictions = (
    len(y_test) -
    correct_predictions
)


print("\n" + "=" * 75)
print("V5 TRAINING COMPLETE")
print("=" * 75)

print("\nClasses:")
for i in range(NUM_CLASSES):
    print(
        f"{i} - {CLASS_NAMES[i]}"
    )

print("\nCAD removed:")
print(
    f"{REMOVED_CLASS} - {REMOVED_CLASS_NAME}"
)

print("\nCorrect predictions:")
print(correct_predictions)

print("\nIncorrect predictions:")
print(incorrect_predictions)

print("\nAccuracy:")
print(accuracy)

print("\nBalanced Accuracy:")
print(balanced_accuracy)

print("\nMacro F1:")
print(macro_f1)

print("\nBest model:")
print(BEST_MODEL_PATH)

print("\nTraining history:")
print(HISTORY_PATH)

print("\nPredictions:")
print(PREDICTIONS_PATH)

print("\nMetrics:")
print(METRICS_PATH)


# ================================================================
# FILES CREATED
# ================================================================

print("\n" + "=" * 75)
print("FILES CREATED")
print("=" * 75)

print("\n1.", BEST_MODEL_PATH)
print("2.", HISTORY_PATH)
print("3.", PREDICTIONS_PATH)
print("4.", METRICS_PATH)

print("\nDone.")