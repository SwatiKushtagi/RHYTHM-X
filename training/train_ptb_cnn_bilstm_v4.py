import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import Model, Input
from tensorflow.keras.layers import (
    Conv1D,
    BatchNormalization,
    MaxPooling1D,
    Dropout,
    Bidirectional,
    LSTM,
    Dense,
    GlobalAveragePooling1D
)
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

BASE = r"dataset_analysis\ptb\preprocessed"
MODEL_DIR = r"models"

os.makedirs(MODEL_DIR, exist_ok=True)


X_PATH = os.path.join(
    BASE,
    "X_ptb_normalized.npy"
)

Y_PATH = os.path.join(
    BASE,
    "y_ptb_final.npy"
)

PROCESSED_PATH = os.path.join(
    BASE,
    "ptb_processed_records.csv"
)

TRAIN_META = os.path.join(
    BASE,
    "train_metadata.csv"
)

VAL_META = os.path.join(
    BASE,
    "val_metadata.csv"
)

TEST_META = os.path.join(
    BASE,
    "test_metadata.csv"
)


# ============================================================
# OUTPUT FILES
# ============================================================

BEST_MODEL = os.path.join(
    MODEL_DIR,
    "ptb_cnn_bilstm_v4_best.keras"
)

HISTORY_FILE = os.path.join(
    MODEL_DIR,
    "ptb_training_history_v4.csv"
)

PREDICTION_FILE = os.path.join(
    MODEL_DIR,
    "ptb_predictions_v4.csv"
)

METRICS_FILE = os.path.join(
    MODEL_DIR,
    "ptb_v4_metrics.csv"
)


# ============================================================
# CLASS INFORMATION
# ============================================================

CLASS_NAMES = {
    0: "Sinus Rhythm",
    1: "Myocardial Infarction",
    2: "Coronary Artery Disease",
    3: "Other Cardiac Abnormality"
}

NUM_CLASSES = 4


# ============================================================
# FOCAL LOSS
# ============================================================

def sparse_categorical_focal_loss(
    gamma=2.0,
    alpha=None
):

    def loss_function(y_true, y_pred):

        y_true = tf.cast(
            tf.reshape(y_true, [-1]),
            tf.int32
        )

        y_pred = tf.clip_by_value(
            y_pred,
            tf.keras.backend.epsilon(),
            1.0 - tf.keras.backend.epsilon()
        )

        y_true_one_hot = tf.one_hot(
            y_true,
            depth=NUM_CLASSES
        )

        cross_entropy = -(
            y_true_one_hot *
            tf.math.log(y_pred)
        )

        focal_weight = tf.pow(
            1.0 - y_pred,
            gamma
        )

        if alpha is not None:

            alpha_tensor = tf.constant(
                alpha,
                dtype=tf.float32
            )

            alpha_weight = (
                y_true_one_hot *
                alpha_tensor
            )

            alpha_weight = tf.reduce_sum(
                alpha_weight,
                axis=-1,
                keepdims=True
            )

        else:

            alpha_weight = 1.0

        loss = (
            alpha_weight *
            focal_weight *
            cross_entropy
        )

        loss = tf.reduce_sum(
            loss,
            axis=-1
        )

        return tf.reduce_mean(loss)

    return loss_function


# ============================================================
# ECG AUGMENTATION
# ============================================================

def augment_ecg_batch(
    X,
    noise_std=0.015,
    amplitude_range=(0.95, 1.05),
    max_shift=100
):

    X_aug = X.copy()

    # --------------------------------------------------------
    # Gaussian noise
    # --------------------------------------------------------

    noise = np.random.normal(
        0,
        noise_std,
        X_aug.shape
    ).astype(np.float32)

    X_aug += noise

    # --------------------------------------------------------
    # Amplitude scaling
    # --------------------------------------------------------

    scale = np.random.uniform(
        amplitude_range[0],
        amplitude_range[1],
        size=(X_aug.shape[0], 1, 1)
    ).astype(np.float32)

    X_aug *= scale

    # --------------------------------------------------------
    # Small temporal shift
    # --------------------------------------------------------

    if max_shift > 0:

        for i in range(len(X_aug)):

            shift = np.random.randint(
                -max_shift,
                max_shift + 1
            )

            if shift != 0:

                X_aug[i] = np.roll(
                    X_aug[i],
                    shift,
                    axis=0
                )

    return X_aug


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 75)
print("PTB CNN-BiLSTM V4 TRAINING")
print("=" * 75)

print("\nLoading ECG arrays...")

X = np.load(X_PATH)
y = np.load(Y_PATH)

print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nDataset labels:")

unique_labels, counts = np.unique(
    y,
    return_counts=True
)

for label, count in zip(
    unique_labels,
    counts
):

    print(
        f"{label} - "
        f"{CLASS_NAMES[int(label)]}: "
        f"{count}"
    )


# ============================================================
# LOAD METADATA
# ============================================================

train_df = pd.read_csv(
    TRAIN_META
)

val_df = pd.read_csv(
    VAL_META
)

test_df = pd.read_csv(
    TEST_META
)

processed_df = pd.read_csv(
    PROCESSED_PATH
)


print("\nDataset split:")

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))


# ============================================================
# VERIFY SPLITS
# ============================================================

train_records = set(
    train_df["record"].astype(str)
)

val_records = set(
    val_df["record"].astype(str)
)

test_records = set(
    test_df["record"].astype(str)
)


print("\nSplit overlap check:")

print(
    "Train-Val:",
    len(train_records & val_records)
)

print(
    "Train-Test:",
    len(train_records & test_records)
)

print(
    "Val-Test:",
    len(val_records & test_records)
)


if (
    len(train_records & val_records) != 0
    or
    len(train_records & test_records) != 0
    or
    len(val_records & test_records) != 0
):

    raise ValueError(
        "DATA LEAKAGE DETECTED!"
    )


# ============================================================
# RECORD → INDEX
# ============================================================

record_to_index = {
    str(record): index
    for index, record
    in enumerate(
        processed_df["record"]
    )
}


def get_indices(metadata):

    indices = []

    for record in metadata["record"]:

        record = str(record)

        if record not in record_to_index:

            raise ValueError(
                f"Record not found: {record}"
            )

        indices.append(
            record_to_index[record]
        )

    return np.array(
        indices,
        dtype=np.int64
    )


train_indices = get_indices(
    train_df
)

val_indices = get_indices(
    val_df
)

test_indices = get_indices(
    test_df
)


# ============================================================
# CREATE DATA SPLITS
# ============================================================

X_train = X[train_indices]
y_train = y[train_indices]

X_val = X[val_indices]
y_val = y[val_indices]

X_test = X[test_indices]
y_test = y[test_indices]


print("\nBefore transpose:")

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


# ============================================================
# TRANSPOSE
# ============================================================

# Original:
#
# samples × leads × time
#
# (516, 12, 5000)
#
# Model:
#
# samples × time × leads
#
# (516, 5000, 12)


X_train = np.transpose(
    X_train,
    (0, 2, 1)
).astype(np.float32)


X_val = np.transpose(
    X_val,
    (0, 2, 1)
).astype(np.float32)


X_test = np.transpose(
    X_test,
    (0, 2, 1)
).astype(np.float32)


print("\nAfter transpose:")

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


# ============================================================
# VERIFY LABELS
# ============================================================

print("\nTraining distribution:")

train_unique, train_counts = np.unique(
    y_train,
    return_counts=True
)

for label, count in zip(
    train_unique,
    train_counts
):

    print(
        f"{label} - "
        f"{CLASS_NAMES[int(label)]}: "
        f"{count}"
    )


print("\nValidation distribution:")

val_unique, val_counts = np.unique(
    y_val,
    return_counts=True
)

for label, count in zip(
    val_unique,
    val_counts
):

    print(
        f"{label} - "
        f"{CLASS_NAMES[int(label)]}: "
        f"{count}"
    )


print("\nTest distribution:")

test_unique, test_counts = np.unique(
    y_test,
    return_counts=True
)

for label, count in zip(
    test_unique,
    test_counts
):

    print(
        f"{label} - "
        f"{CLASS_NAMES[int(label)]}: "
        f"{count}"
    )


# ============================================================
# CLASS WEIGHTS
# ============================================================

classes = np.array(
    [0, 1, 2, 3]
)

raw_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)


print("\nRaw class weights:")

for cls, weight in zip(
    classes,
    raw_weights
):

    print(
        f"{cls} - "
        f"{CLASS_NAMES[int(cls)]}: "
        f"{weight:.4f}"
    )


# ============================================================
# MODERATE CLASS WEIGHTS
# ============================================================

# We do NOT use the raw weight 11+ for CAD.
#
# Extremely large weights can cause unstable training
# because CAD has only 8 training records.
#
# We use the square root of the balanced weight.

class_weights = {}

for cls, weight in zip(
    classes,
    raw_weights
):

    class_weights[int(cls)] = float(
        np.sqrt(weight)
    )


print("\nModerated class weights:")

for cls in sorted(class_weights):

    print(
        f"{cls} - "
        f"{CLASS_NAMES[cls]}: "
        f"{class_weights[cls]:.4f}"
    )


# ============================================================
# FOCAL LOSS ALPHA
# ============================================================

alpha = np.ones(
    NUM_CLASSES,
    dtype=np.float32
)


# Slightly emphasize minority classes,
# but do not massively overweight CAD.

alpha[0] = 1.00
alpha[1] = 0.75
alpha[2] = 1.50
alpha[3] = 1.20


print("\nFocal alpha:")

for i in range(NUM_CLASSES):

    print(
        f"{i} - "
        f"{CLASS_NAMES[i]}: "
        f"{alpha[i]:.2f}"
    )


# ============================================================
# MODEL
# ============================================================

print("\n")
print("=" * 75)
print("BUILDING V4 MODEL")
print("=" * 75)


inputs = Input(
    shape=(5000, 12),
    name="ecg_input"
)


# ============================================================
# CNN BLOCK 1
# ============================================================

x = Conv1D(
    filters=32,
    kernel_size=9,
    padding="same",
    activation="relu"
)(inputs)

x = BatchNormalization()(x)

x = MaxPooling1D(
    pool_size=2
)(x)

x = Dropout(
    0.15
)(x)


# ============================================================
# CNN BLOCK 2
# ============================================================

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
    0.20
)(x)


# ============================================================
# CNN BLOCK 3
# ============================================================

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
    0.25
)(x)


# ============================================================
# CNN BLOCK 4
# ============================================================

x = Conv1D(
    filters=128,
    kernel_size=3,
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


# ============================================================
# BiLSTM
# ============================================================

x = Bidirectional(
    LSTM(
        64,
        return_sequences=True,
        dropout=0.15
    )
)(x)


x = Bidirectional(
    LSTM(
        32,
        return_sequences=True,
        dropout=0.15
    )
)(x)


# ============================================================
# GLOBAL POOLING
# ============================================================

x_avg = GlobalAveragePooling1D()(x)


# ============================================================
# DENSE
# ============================================================

x = Dense(
    64,
    activation="relu"
)(x_avg)

x = Dropout(
    0.35
)(x)


# ============================================================
# OUTPUT
# ============================================================

outputs = Dense(
    NUM_CLASSES,
    activation="softmax",
    name="prediction"
)(x)


model = Model(
    inputs=inputs,
    outputs=outputs,
    name="PTB_CNN_BiLSTM_V4"
)


# ============================================================
# COMPILE
# ============================================================

model.compile(

    optimizer=Adam(
        learning_rate=1e-4
    ),

    loss=sparse_categorical_focal_loss(
        gamma=2.0,
        alpha=alpha
    ),

    metrics=[
        "accuracy"
    ]
)


print("\nModel summary:")

model.summary()


# ============================================================
# CALLBACKS
# ============================================================

checkpoint = ModelCheckpoint(

    BEST_MODEL,

    monitor="val_loss",

    save_best_only=True,

    mode="min",

    verbose=1
)


early_stopping = EarlyStopping(

    monitor="val_loss",

    patience=10,

    restore_best_weights=True,

    mode="min",

    verbose=1
)


reduce_lr = ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=4,

    min_lr=1e-6,

    mode="min",

    verbose=1
)


# ============================================================
# DATA AUGMENTATION
# ============================================================

print("\n")
print("=" * 75)
print("CREATING AUGMENTED TRAINING DATA")
print("=" * 75)


# Create one moderately augmented copy.
#
# Validation and test remain untouched.

X_train_aug = augment_ecg_batch(
    X_train,
    noise_std=0.015,
    amplitude_range=(0.95, 1.05),
    max_shift=100
)


X_train_combined = np.concatenate(
    [
        X_train,
        X_train_aug
    ],
    axis=0
)


y_train_combined = np.concatenate(
    [
        y_train,
        y_train
    ],
    axis=0
)


print(
    "Original training samples:",
    len(X_train)
)

print(
    "Augmented training samples:",
    len(X_train_aug)
)

print(
    "Final training samples:",
    len(X_train_combined)
)


# ============================================================
# SHUFFLE
# ============================================================

shuffle_indices = np.random.permutation(
    len(X_train_combined)
)


X_train_combined = (
    X_train_combined[
        shuffle_indices
    ]
)


y_train_combined = (
    y_train_combined[
        shuffle_indices
    ]
)


# ============================================================
# TRAIN
# ============================================================

print("\n")
print("=" * 75)
print("STARTING V4 TRAINING")
print("=" * 75)


history = model.fit(

    X_train_combined,

    y_train_combined,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=60,

    batch_size=16,

    class_weight=class_weights,

    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ],

    verbose=1
)


# ============================================================
# SAVE HISTORY
# ============================================================

history_df = pd.DataFrame(
    history.history
)


history_df.to_csv(
    HISTORY_FILE,
    index=False
)


# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\n")
print("=" * 75)
print("LOADING BEST V4 MODEL")
print("=" * 75)


best_model = tf.keras.models.load_model(

    BEST_MODEL,

    custom_objects={
        "loss_function":
        sparse_categorical_focal_loss(
            gamma=2.0,
            alpha=alpha
        )
    }
)


# ============================================================
# TEST
# ============================================================

print("\n")
print("=" * 75)
print("TESTING BEST V4 MODEL")
print("=" * 75)


test_loss, test_accuracy = (
    best_model.evaluate(
        X_test,
        y_test,
        verbose=1
    )
)


print("\nTest Loss:")
print(test_loss)

print("\nTest Accuracy:")
print(test_accuracy)


# ============================================================
# PREDICTIONS
# ============================================================

print("\n")
print("=" * 75)
print("GENERATING TEST PREDICTIONS")
print("=" * 75)


probabilities = best_model.predict(
    X_test,
    verbose=1
)


predictions = np.argmax(
    probabilities,
    axis=1
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_df = test_df.copy()


prediction_df["true_class"] = (
    y_test
)


prediction_df["predicted_class"] = (
    predictions
)


prediction_df["true_class_name"] = [
    CLASS_NAMES[int(x)]
    for x in y_test
]


prediction_df["predicted_class_name"] = [
    CLASS_NAMES[int(x)]
    for x in predictions
]


# Add probabilities

for i in range(NUM_CLASSES):

    prediction_df[
        f"prob_{CLASS_NAMES[i]}"
    ] = probabilities[:, i]


prediction_df.to_csv(
    PREDICTION_FILE,
    index=False
)


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    predictions
)


balanced_accuracy = balanced_accuracy_score(
    y_test,
    predictions
)


macro_precision = precision_score(
    y_test,
    predictions,
    labels=[0, 1, 2, 3],
    average="macro",
    zero_division=0
)


macro_recall = recall_score(
    y_test,
    predictions,
    labels=[0, 1, 2, 3],
    average="macro",
    zero_division=0
)


macro_f1 = f1_score(
    y_test,
    predictions,
    labels=[0, 1, 2, 3],
    average="macro",
    zero_division=0
)


weighted_f1 = f1_score(
    y_test,
    predictions,
    labels=[0, 1, 2, 3],
    average="weighted",
    zero_division=0
)


# ============================================================
# PRINT METRICS
# ============================================================

print("\n")
print("=" * 75)
print("V4 DETAILED EVALUATION")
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


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n")
print("CLASSIFICATION REPORT")
print("-" * 75)


report = classification_report(

    y_test,

    predictions,

    labels=[0, 1, 2, 3],

    target_names=[
        CLASS_NAMES[0],
        CLASS_NAMES[1],
        CLASS_NAMES[2],
        CLASS_NAMES[3]
    ],

    digits=4,

    zero_division=0
)


print(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n")
print("CONFUSION MATRIX")
print("-" * 75)


cm = confusion_matrix(

    y_test,

    predictions,

    labels=[0, 1, 2, 3]
)


print(cm)


print("\nRows = True Class")
print("Columns = Predicted Class")


print("\nClass mapping:")

for i in range(NUM_CLASSES):

    print(
        f"{i} = {CLASS_NAMES[i]}"
    )


# ============================================================
# PREDICTION DISTRIBUTION
# ============================================================

print("\n")
print("PREDICTION DISTRIBUTION")
print("-" * 75)


prediction_counts = (
    pd.Series(predictions)
    .value_counts()
    .reindex(
        [0, 1, 2, 3],
        fill_value=0
    )
)


for class_id, count in (
    prediction_counts.items()
):

    print(
        f"{CLASS_NAMES[class_id]:35s}"
        f"{count}"
    )


# ============================================================
# TRUE DISTRIBUTION
# ============================================================

print("\n")
print("TRUE TEST DISTRIBUTION")
print("-" * 75)


true_counts = (
    pd.Series(y_test)
    .value_counts()
    .reindex(
        [0, 1, 2, 3],
        fill_value=0
    )
)


for class_id, count in (
    true_counts.items()
):

    print(
        f"{CLASS_NAMES[class_id]:35s}"
        f"{count}"
    )


# ============================================================
# PER-CLASS ACCURACY
# ============================================================

print("\n")
print("PER-CLASS ACCURACY")
print("-" * 75)


for class_id in range(NUM_CLASSES):

    mask = (
        y_test == class_id
    )

    total = int(
        mask.sum()
    )

    correct = int(
        (
            predictions[mask]
            == class_id
        ).sum()
    )

    if total > 0:

        class_accuracy = (
            correct / total
        )

    else:

        class_accuracy = 0.0


    print(
        f"{CLASS_NAMES[class_id]:35s}"
        f"{class_accuracy:.4f} "
        f"({correct}/{total})"
    )


# ============================================================
# SAVE METRICS
# ============================================================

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
        test_loss

}


pd.DataFrame(
    [metrics]
).to_csv(
    METRICS_FILE,
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

correct_predictions = int(
    (
        predictions == y_test
    ).sum()
)


incorrect_predictions = (
    len(y_test)
    - correct_predictions
)


print("\n")
print("=" * 75)
print("V4 TRAINING COMPLETE")
print("=" * 75)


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
print(BEST_MODEL)


print("\nTraining history:")
print(HISTORY_FILE)


print("\nPredictions:")
print(PREDICTION_FILE)


print("\nMetrics:")
print(METRICS_FILE)


print("\n")
print("=" * 75)
print("FILES CREATED")
print("=" * 75)


print(
    "\n1.",
    BEST_MODEL
)

print(
    "2.",
    HISTORY_FILE
)

print(
    "3.",
    PREDICTION_FILE
)

print(
    "4.",
    METRICS_FILE
)


print("\nDone.")