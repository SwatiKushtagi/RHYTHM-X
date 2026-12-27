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

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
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

X_PATH = os.path.join(
    BASE_DIR,
    "X_ptb_normalized.npy"
)

Y_PATH = os.path.join(
    BASE_DIR,
    "y_ptb_final.npy"
)

TRAIN_META = os.path.join(
    BASE_DIR,
    "train_metadata.csv"
)

VAL_META = os.path.join(
    BASE_DIR,
    "val_metadata.csv"
)

TEST_META = os.path.join(
    BASE_DIR,
    "test_metadata.csv"
)

PROCESSED_RECORDS = os.path.join(
    BASE_DIR,
    "ptb_processed_records.csv"
)


BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ptb_cnn_bilstm_v5_2_best.keras"
)

HISTORY_PATH = os.path.join(
    MODEL_DIR,
    "ptb_training_history_v5_2.csv"
)

PREDICTIONS_PATH = os.path.join(
    MODEL_DIR,
    "ptb_predictions_v5_2.csv"
)

METRICS_PATH = os.path.join(
    MODEL_DIR,
    "ptb_v5_2_metrics.csv"
)


# ================================================================
# 2 CLASS DEFINITION
# ================================================================

CLASS_NAMES = {
    0: "Non-Myocardial Infarction",
    1: "Myocardial Infarction"
}

NUM_CLASSES = 2

MI_ORIGINAL_CLASS = 1
CAD_ORIGINAL_CLASS = 2

# Original classes:
#
# 0 = Sinus Rhythm
# 1 = Myocardial Infarction
# 2 = Coronary Artery Disease
# 3 = Other Cardiac Abnormality
#
# New:
#
# 0 = Non-MI
# 1 = MI


# ================================================================
# HEADER
# ================================================================

print("=" * 75)
print("PTB CNN-BiLSTM V5.2 TRAINING")
print("2-CLASS MI DETECTION MODEL")
print("=" * 75)

print("\nClasses:")
print("0 - Non-Myocardial Infarction")
print("1 - Myocardial Infarction")

print("\nCAD:")
print("Removed")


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


# ================================================================
# ORIGINAL DISTRIBUTION
# ================================================================

print("\nOriginal label distribution:")

unique_labels, counts = np.unique(
    y_original,
    return_counts=True
)

original_names = {
    0: "Sinus Rhythm",
    1: "Myocardial Infarction",
    2: "Coronary Artery Disease",
    3: "Other Cardiac Abnormality"
}

for label, count in zip(
    unique_labels,
    counts
):

    print(
        f"{label} - "
        f"{original_names.get(int(label), 'Unknown')}: "
        f"{count}"
    )


# ================================================================
# REMOVE CAD
# ================================================================

print("\n" + "=" * 75)
print("REMOVING CAD")
print("=" * 75)

keep_mask = (
    y_original != CAD_ORIGINAL_CLASS
)

X = X[keep_mask]

y_original = y_original[
    keep_mask
]

print(
    "X after CAD removal:",
    X.shape
)

print(
    "y after CAD removal:",
    y_original.shape
)


# ================================================================
# CREATE BINARY LABELS
# ================================================================

print("\n" + "=" * 75)
print("CREATING BINARY LABELS")
print("=" * 75)

# MI = 1
# Everything else = 0

y = np.where(
    y_original == MI_ORIGINAL_CLASS,
    1,
    0
).astype(np.int32)


print("\nBinary distribution:")

for label in range(NUM_CLASSES):

    count = np.sum(
        y == label
    )

    print(
        f"{label} - "
        f"{CLASS_NAMES[label]}: "
        f"{count}"
    )


# ================================================================
# LOAD METADATA
# ================================================================

print("\n" + "=" * 75)
print("LOADING METADATA")
print("=" * 75)

train_meta = pd.read_csv(
    TRAIN_META
)

val_meta = pd.read_csv(
    VAL_META
)

test_meta = pd.read_csv(
    TEST_META
)

print(
    "Original Train:",
    len(train_meta)
)

print(
    "Original Validation:",
    len(val_meta)
)

print(
    "Original Test:",
    len(test_meta)
)


# ================================================================
# REMOVE CAD FROM METADATA
# ================================================================

train_meta = train_meta[
    train_meta["class_id"] != CAD_ORIGINAL_CLASS
].copy()

val_meta = val_meta[
    val_meta["class_id"] != CAD_ORIGINAL_CLASS
].copy()

test_meta = test_meta[
    test_meta["class_id"] != CAD_ORIGINAL_CLASS
].copy()


# ================================================================
# CREATE BINARY METADATA LABELS
# ================================================================

train_meta["new_class_id"] = np.where(
    train_meta["class_id"] == MI_ORIGINAL_CLASS,
    1,
    0
)

val_meta["new_class_id"] = np.where(
    val_meta["class_id"] == MI_ORIGINAL_CLASS,
    1,
    0
)

test_meta["new_class_id"] = np.where(
    test_meta["class_id"] == MI_ORIGINAL_CLASS,
    1,
    0
)


# ================================================================
# RECORD SPLITS
# ================================================================

train_records = set(
    train_meta["record"]
)

val_records = set(
    val_meta["record"]
)

test_records = set(
    test_meta["record"]
)


print("\nSplits:")

print(
    "Train:",
    len(train_meta)
)

print(
    "Validation:",
    len(val_meta)
)

print(
    "Test:",
    len(test_meta)
)


print("\nSplit overlap:")

print(
    "Train-Val:",
    len(
        train_records &
        val_records
    )
)

print(
    "Train-Test:",
    len(
        train_records &
        test_records
    )
)

print(
    "Val-Test:",
    len(
        val_records &
        test_records
    )
)


# ================================================================
# RECORD -> ORIGINAL INDEX
# ================================================================

processed_df = pd.read_csv(
    PROCESSED_RECORDS
)

original_record_to_index = {
    record: index
    for index, record
    in enumerate(
        processed_df["record"].tolist()
    )
}


# ================================================================
# ORIGINAL INDICES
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
# FILTERED INDEX MAPPING
# ================================================================

kept_original_indices = np.where(
    keep_mask
)[0]


original_to_filtered_index = {
    int(original_index): int(filtered_index)

    for filtered_index,
    original_index

    in enumerate(
        kept_original_indices
    )
}


# ================================================================
# FINAL INDICES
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
# VERIFY
# ================================================================

print("\n" + "=" * 75)
print("VERIFYING INDICES")
print("=" * 75)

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
    "Filtered X samples:",
    len(X)
)

assert len(train_indices) == len(train_meta)
assert len(val_indices) == len(val_meta)
assert len(test_indices) == len(test_meta)

assert train_indices.max() < len(X)
assert val_indices.max() < len(X)
assert test_indices.max() < len(X)


# ================================================================
# EXTRACT SPLITS
# ================================================================

X_train = X[
    train_indices
]

X_val = X[
    val_indices
]

X_test = X[
    test_indices
]

y_train = y[
    train_indices
]

y_val = y[
    val_indices
]

y_test = y[
    test_indices
]


# ================================================================
# SPLIT SHAPES
# ================================================================

print("\n" + "=" * 75)
print("DATA SPLIT SHAPES")
print("=" * 75)

print(
    "X_train:",
    X_train.shape
)

print(
    "X_val:",
    X_val.shape
)

print(
    "X_test:",
    X_test.shape
)

print(
    "y_train:",
    y_train.shape
)

print(
    "y_val:",
    y_val.shape
)

print(
    "y_test:",
    y_test.shape
)


# ================================================================
# DISTRIBUTION
# ================================================================

def print_distribution(
    name,
    labels
):

    print(
        f"\n{name} distribution:"
    )

    for label in range(
        NUM_CLASSES
    ):

        count = np.sum(
            labels == label
        )

        print(
            f"{label} - "
            f"{CLASS_NAMES[label]}: "
            f"{count}"
        )


print_distribution(
    "Training",
    y_train
)

print_distribution(
    "Validation",
    y_val
)

print_distribution(
    "Test",
    y_test
)


# ================================================================
# TRANSPOSE
# ================================================================

print("\n" + "=" * 75)
print("TRANSFORMING ECG DATA")
print("=" * 75)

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


print(
    "X_train:",
    X_train.shape
)

print(
    "X_val:",
    X_val.shape
)

print(
    "X_test:",
    X_test.shape
)


# ================================================================
# SANITY CHECK
# ================================================================

print("\n" + "=" * 75)
print("DATA SANITY CHECK")
print("=" * 75)

print(
    "Train NaN:",
    np.isnan(X_train).sum()
)

print(
    "Validation NaN:",
    np.isnan(X_val).sum()
)

print(
    "Test NaN:",
    np.isnan(X_test).sum()
)

print(
    "Train Inf:",
    np.isinf(X_train).sum()
)

print(
    "Validation Inf:",
    np.isinf(X_val).sum()
)

print(
    "Test Inf:",
    np.isinf(X_test).sum()
)


# ================================================================
# TARGETED AUGMENTATION
# ================================================================

print("\n" + "=" * 75)
print("CREATING TARGETED AUGMENTATION")
print("=" * 75)


def augment_samples(
    X_data,
    y_data,
    target_count,
    seed=42
):

    rng = np.random.default_rng(
        seed
    )

    class_indices = np.where(
        y_data == 0
    )[0]

    current_count = len(
        class_indices
    )

    if current_count >= target_count:

        return np.empty(
            (0,) + X_data.shape[1:],
            dtype=np.float32
        )

    number_needed = (
        target_count -
        current_count
    )

    selected = rng.choice(
        class_indices,
        size=number_needed,
        replace=True
    )

    X_selected = X_data[
        selected
    ].copy()

    noise = rng.normal(
        0,
        0.01,
        size=X_selected.shape
    ).astype(
        np.float32
    )

    scales = rng.uniform(
        0.97,
        1.03,
        size=(
            number_needed,
            1,
            1
        )
    ).astype(
        np.float32
    )

    X_selected = (
        X_selected + noise
    ) * scales

    return X_selected.astype(
        np.float32
    )


# Balance NON-MI closer to MI count

mi_count = np.sum(
    y_train == 1
)

non_mi_count = np.sum(
    y_train == 0
)

target_non_mi = mi_count

print(
    "Current Non-MI:",
    non_mi_count
)

print(
    "Current MI:",
    mi_count
)

print(
    "Target Non-MI:",
    target_non_mi
)


X_non_mi_aug = augment_samples(
    X_train,
    y_train,
    target_non_mi,
    seed=SEED
)

y_non_mi_aug = np.zeros(
    len(X_non_mi_aug),
    dtype=np.int32
)


print(
    "Generated augmented Non-MI:",
    len(X_non_mi_aug)
)


# ================================================================
# COMBINE
# ================================================================

X_train_final = np.concatenate(
    [
        X_train,
        X_non_mi_aug
    ],
    axis=0
)

y_train_final = np.concatenate(
    [
        y_train,
        y_non_mi_aug
    ],
    axis=0
)


print(
    "\nFinal training samples:",
    len(X_train_final)
)

print_distribution(
    "Final training",
    y_train_final
)


# ================================================================
# SHUFFLE
# ================================================================

rng = np.random.default_rng(
    SEED
)

indices = rng.permutation(
    len(X_train_final)
)

X_train_final = X_train_final[
    indices
]

y_train_final = y_train_final[
    indices
]


# ================================================================
# MODEL
# ================================================================

print("\n" + "=" * 75)
print("BUILDING V5.2 MODEL")
print("=" * 75)


input_layer = Input(
    shape=(5000, 12),
    name="ecg_input"
)


# CNN 1

x = Conv1D(
    32,
    7,
    padding="same",
    activation="relu"
)(input_layer)

x = BatchNormalization()(x)

x = MaxPooling1D(
    2
)(x)

x = Dropout(
    0.20
)(x)


# CNN 2

x = Conv1D(
    64,
    7,
    padding="same",
    activation="relu"
)(x)

x = BatchNormalization()(x)

x = MaxPooling1D(
    2
)(x)

x = Dropout(
    0.25
)(x)


# CNN 3

x = Conv1D(
    128,
    5,
    padding="same",
    activation="relu"
)(x)

x = BatchNormalization()(x)

x = MaxPooling1D(
    2
)(x)

x = Dropout(
    0.30
)(x)


# CNN 4

x = Conv1D(
    128,
    5,
    padding="same",
    activation="relu"
)(x)

x = BatchNormalization()(x)

x = MaxPooling1D(
    2
)(x)

x = Dropout(
    0.30
)(x)


# BiLSTM 1

x = Bidirectional(
    LSTM(
        64,
        return_sequences=True,
        dropout=0.20
    )
)(x)


# BiLSTM 2

x = Bidirectional(
    LSTM(
        32,
        return_sequences=True,
        dropout=0.20
    )
)(x)


# Global pooling

x = GlobalAveragePooling1D()(
    x
)


# Dense

x = Dense(
    64,
    activation="relu"
)(x)

x = Dropout(
    0.40
)(x)


# Output

output_layer = Dense(
    1,
    activation="sigmoid",
    name="prediction"
)(x)


model = Model(
    inputs=input_layer,
    outputs=output_layer,
    name="PTB_CNN_BiLSTM_V5_2"
)


# ================================================================
# COMPILE
# ================================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=3e-5
    ),

    loss="binary_crossentropy",

    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(
            name="auc"
        ),
        tf.keras.metrics.Precision(
            name="precision"
        ),
        tf.keras.metrics.Recall(
            name="recall"
        )
    ]
)


print("\nModel summary:")

model.summary()


# ================================================================
# CALLBACKS
# ================================================================

checkpoint = ModelCheckpoint(

    BEST_MODEL_PATH,

    monitor="val_auc",

    mode="max",

    save_best_only=True,

    verbose=1
)


early_stopping = EarlyStopping(

    monitor="val_auc",

    mode="max",

    patience=10,

    restore_best_weights=True,

    verbose=1
)


reduce_lr = ReduceLROnPlateau(

    monitor="val_loss",

    mode="min",

    factor=0.5,

    patience=3,

    min_lr=1e-7,

    verbose=1
)


csv_logger = CSVLogger(

    HISTORY_PATH,

    append=False
)


# ================================================================
# TRAIN
# ================================================================

print("\n" + "=" * 75)
print("STARTING V5.2 TRAINING")
print("=" * 75)


history = model.fit(

    X_train_final,

    y_train_final,

    validation_data=(

        X_val,

        y_val
    ),

    epochs=50,

    batch_size=16,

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
# SAVE HISTORY
# ================================================================

history_df = pd.DataFrame(
    history.history
)

history_df.to_csv(
    HISTORY_PATH,
    index=False
)


# ================================================================
# LOAD BEST MODEL
# ================================================================

print("\n" + "=" * 75)
print("LOADING BEST V5.2 MODEL")
print("=" * 75)


best_model = tf.keras.models.load_model(
    BEST_MODEL_PATH
)


# ================================================================
# TEST
# ================================================================

print("\n" + "=" * 75)
print("TESTING BEST V5.2 MODEL")
print("=" * 75)


test_results = best_model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print(
    "\nTest results:"
)

for name, value in zip(
    best_model.metrics_names,
    test_results
):

    print(
        f"{name}: {value:.4f}"
    )


# ================================================================
# PREDICTIONS
# ================================================================

print("\n" + "=" * 75)
print("GENERATING PREDICTIONS")
print("=" * 75)


probabilities = best_model.predict(
    X_test,
    verbose=1
).ravel()


# 0.5 threshold initially

y_pred = (
    probabilities >= 0.5
).astype(
    np.int32
)


# ================================================================
# DISTRIBUTION
# ================================================================

print("\n" + "=" * 75)
print("PREDICTION DISTRIBUTION")
print("=" * 75)


for label in range(
    NUM_CLASSES
):

    count = np.sum(
        y_pred == label
    )

    print(
        f"{label} - "
        f"{CLASS_NAMES[label]}: "
        f"{count}"
    )


print_distribution(
    "TRUE TEST",
    y_test
)


# ================================================================
# METRICS
# ================================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

balanced_accuracy = (
    balanced_accuracy_score(
        y_test,
        y_pred
    )
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    probabilities
)


# ================================================================
# EVALUATION
# ================================================================

print("\n" + "=" * 75)
print("V5.2 DETAILED EVALUATION")
print("=" * 75)


print(
    f"\nAccuracy          : {accuracy:.4f}"
)

print(
    f"Balanced Accuracy : {balanced_accuracy:.4f}"
)

print(
    f"Precision         : {precision:.4f}"
)

print(
    f"Recall            : {recall:.4f}"
)

print(
    f"F1 Score          : {f1:.4f}"
)

print(
    f"ROC-AUC           : {roc_auc:.4f}"
)


# ================================================================
# CLASSIFICATION REPORT
# ================================================================

print("\n" + "=" * 75)
print("CLASSIFICATION REPORT")
print("=" * 75)


print(
    classification_report(

        y_test,

        y_pred,

        labels=[0, 1],

        target_names=[

            CLASS_NAMES[0],

            CLASS_NAMES[1]

        ],

        digits=4,

        zero_division=0
    )
)


# ================================================================
# CONFUSION MATRIX
# ================================================================

print("\n" + "=" * 75)
print("CONFUSION MATRIX")
print("=" * 75)


cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)


print(cm)

print(
    "\nRows = True"
)

print(
    "Columns = Predicted"
)


# ================================================================
# SAVE PREDICTIONS
# ================================================================

prediction_records = []

test_record_list = (
    test_meta["record"].tolist()
)


for i in range(
    len(test_indices)
):

    true_label = int(
        y_test[i]
    )

    predicted_label = int(
        y_pred[i]
    )

    prediction_records.append({

        "record":
            test_record_list[i],

        "true_class":
            true_label,

        "true_class_name":
            CLASS_NAMES[
                true_label
            ],

        "predicted_class":
            predicted_label,

        "predicted_class_name":
            CLASS_NAMES[
                predicted_label
            ],

        "probability_non_mi":
            float(
                1 -
                probabilities[i]
            ),

        "probability_mi":
            float(
                probabilities[i]
            ),

        "correct":
            bool(
                true_label ==
                predicted_label
            )
    })


predictions_df = pd.DataFrame(
    prediction_records
)

predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)


# ================================================================
# SAVE METRICS
# ================================================================

metrics = {

    "accuracy":
        accuracy,

    "balanced_accuracy":
        balanced_accuracy,

    "precision":
        precision,

    "recall":
        recall,

    "f1":
        f1,

    "roc_auc":
        roc_auc,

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


# ================================================================
# FINAL SUMMARY
# ================================================================

correct = np.sum(
    y_test == y_pred
)

incorrect = (
    len(y_test) -
    correct
)


print("\n" + "=" * 75)
print("V5.2 TRAINING COMPLETE")
print("=" * 75)


print(
    "\nTask:"
)

print(
    "Myocardial Infarction "
    "vs Non-Myocardial Infarction"
)


print(
    "\nCorrect predictions:",
    correct
)

print(
    "Incorrect predictions:",
    incorrect
)

print(
    "\nAccuracy:",
    accuracy
)

print(
    "Balanced Accuracy:",
    balanced_accuracy
)

print(
    "F1:",
    f1
)

print(
    "ROC-AUC:",
    roc_auc
)


print(
    "\nBest model:",
    BEST_MODEL_PATH
)

print(
    "Training history:",
    HISTORY_PATH
)

print(
    "Predictions:",
    PREDICTIONS_PATH
)

print(
    "Metrics:",
    METRICS_PATH
)


print("\n" + "=" * 75)
print("FILES CREATED")
print("=" * 75)

print(
    "\n1.",
    BEST_MODEL_PATH
)

print(
    "2.",
    HISTORY_PATH
)

print(
    "3.",
    PREDICTIONS_PATH
)

print(
    "4.",
    METRICS_PATH
)

print("\nDone.")