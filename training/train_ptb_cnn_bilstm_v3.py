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

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)


# ============================================================
# RANDOM SEED
# ============================================================

SEED = 42

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# CONFIGURATION
# ============================================================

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


BEST_MODEL = os.path.join(
    MODEL_DIR,
    "ptb_cnn_bilstm_v3_best.keras"
)

HISTORY_FILE = os.path.join(
    MODEL_DIR,
    "ptb_training_history_v3.csv"
)

PREDICTION_FILE = os.path.join(
    MODEL_DIR,
    "ptb_predictions_v3.csv"
)

METRICS_FILE = os.path.join(
    MODEL_DIR,
    "ptb_v3_metrics.csv"
)


# ============================================================
# CLASS MAPPING
# ============================================================

CLASS_NAMES = {
    0: "Sinus Rhythm",
    1: "Myocardial Infarction",
    2: "Coronary Artery Disease",
    3: "Other Cardiac Abnormality"
}

NUM_CLASSES = 4

LABELS = [0, 1, 2, 3]


# ============================================================
# START
# ============================================================

print("=" * 80)
print("PTB CNN-BiLSTM V3")
print("=" * 80)

print("\nClass mapping:")

for i in LABELS:
    print(f"{i} = {CLASS_NAMES[i]}")


# ============================================================
# LOAD DATA
# ============================================================

print("\n" + "=" * 80)
print("LOADING DATA")
print("=" * 80)

X = np.load(X_PATH)
y = np.load(Y_PATH)

processed_df = pd.read_csv(PROCESSED_PATH)

train_df = pd.read_csv(TRAIN_META)
val_df = pd.read_csv(VAL_META)
test_df = pd.read_csv(TEST_META)


print("\nX shape:", X.shape)
print("y shape:", y.shape)
print("Processed records:", len(processed_df))

print("\nTrain:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))


# ============================================================
# VERIFY LABELS
# ============================================================

print("\n" + "=" * 80)
print("VERIFYING LABELS")
print("=" * 80)

metadata_labels = processed_df["class_id"].to_numpy(dtype=np.int64)

print("Unique y labels:",
      sorted(np.unique(y).tolist()))

print("Unique metadata labels:",
      sorted(np.unique(metadata_labels).tolist()))


mismatch_count = np.sum(
    y.astype(np.int64) != metadata_labels
)

print("Label mismatches:", mismatch_count)

if mismatch_count != 0:
    raise ValueError(
        "ERROR: y_ptb_final.npy and ptb_processed_records.csv "
        "do not have matching labels."
    )

print("Label verification PASSED.")


# ============================================================
# VERIFY RECORD COUNTS
# ============================================================

print("\n" + "=" * 80)
print("DATASET DISTRIBUTION")
print("=" * 80)

print("\nComplete dataset:")

for class_id in LABELS:

    count = np.sum(y == class_id)

    print(
        f"{class_id} - "
        f"{CLASS_NAMES[class_id]:35s} : "
        f"{count}"
    )


print("\nTrain distribution:")
print(train_df["class_name"].value_counts())


print("\nValidation distribution:")
print(val_df["class_name"].value_counts())


print("\nTest distribution:")
print(test_df["class_name"].value_counts())


# ============================================================
# RECORD -> ARRAY INDEX
# ============================================================

print("\n" + "=" * 80)
print("BUILDING RECORD INDEX")
print("=" * 80)


record_to_index = {
    str(record): index
    for index, record
    in enumerate(processed_df["record"])
}


def get_indices(metadata):

    indices = []

    for record in metadata["record"]:

        record = str(record)

        if record not in record_to_index:

            raise ValueError(
                f"Record not found in processed dataset: {record}"
            )

        indices.append(
            record_to_index[record]
        )

    return np.array(
        indices,
        dtype=np.int64
    )


train_indices = get_indices(train_df)
val_indices = get_indices(val_df)
test_indices = get_indices(test_df)


print("Train indices:", len(train_indices))
print("Validation indices:", len(val_indices))
print("Test indices:", len(test_indices))


# ============================================================
# CREATE DATA SPLITS
# ============================================================

X_train = X[train_indices]
y_train = y[train_indices]

X_val = X[val_indices]
y_val = y[val_indices]

X_test = X[test_indices]
y_test = y[test_indices]


# ============================================================
# VERIFY SPLIT LABELS
# ============================================================

print("\n" + "=" * 80)
print("SPLIT LABEL VERIFICATION")
print("=" * 80)


def print_distribution(name, labels):

    print(f"\n{name}")

    for class_id in LABELS:

        count = np.sum(labels == class_id)

        print(
            f"{class_id} - "
            f"{CLASS_NAMES[class_id]:35s} : "
            f"{count}"
        )


print_distribution(
    "TRAIN",
    y_train
)

print_distribution(
    "VALIDATION",
    y_val
)

print_distribution(
    "TEST",
    y_test
)


# ============================================================
# TRANSPOSE DATA
# ============================================================

print("\n" + "=" * 80)
print("PREPARING ECG INPUT")
print("=" * 80)

print("\nBefore transpose:")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)


# Original:
# samples, leads, time
#
# Model:
# samples, time, leads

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
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)


# ============================================================
# SANITY CHECK
# ============================================================

if X_train.shape[1:] != (5000, 12):

    raise ValueError(
        f"Unexpected ECG input shape: {X_train.shape[1:]}"
    )


# ============================================================
# CLASS WEIGHTS
# ============================================================

print("\n" + "=" * 80)
print("CALCULATING CONSERVATIVE CLASS WEIGHTS")
print("=" * 80)


classes = np.unique(y_train)

raw_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)


print("\nOriginal balanced weights:")

for cls, weight in zip(
    classes,
    raw_weights
):

    print(
        f"{cls} - "
        f"{CLASS_NAMES[int(cls)]:35s} : "
        f"{weight:.4f}"
    )


# ------------------------------------------------------------
# IMPORTANT
#
# The original balanced weight for CAD is around 11.
#
# That is too aggressive for only 8 training examples.
#
# We use sqrt(weight) and cap the maximum.
# ------------------------------------------------------------

class_weights = {}

for cls, weight in zip(
    classes,
    raw_weights
):

    adjusted_weight = np.sqrt(weight)

    adjusted_weight = min(
        adjusted_weight,
        3.0
    )

    class_weights[int(cls)] = float(
        adjusted_weight
    )


print("\nConservative weights used for V3:")

for cls in sorted(class_weights):

    print(
        f"{cls} - "
        f"{CLASS_NAMES[cls]:35s} : "
        f"{class_weights[cls]:.4f}"
    )


# ============================================================
# MODEL
# ============================================================

print("\n" + "=" * 80)
print("BUILDING CNN-BiLSTM V3")
print("=" * 80)


inputs = Input(
    shape=(5000, 12),
    name="ecg_input"
)


# ============================================================
# CNN BLOCK 1
# ============================================================

x = Conv1D(
    filters=32,
    kernel_size=7,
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
        return_sequences=False,
        dropout=0.15
    )
)(x)


# ============================================================
# DENSE
# ============================================================

x = Dense(
    64,
    activation="relu"
)(x)

x = BatchNormalization()(x)

x = Dropout(
    0.30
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
    name="PTB_CNN_BiLSTM_V3"
)


# ============================================================
# COMPILE
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-4
    ),

    loss="sparse_categorical_crossentropy",

    metrics=[
        "accuracy"
    ]
)


print("\nModel created successfully.")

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
# TRAIN
# ============================================================

print("\n" + "=" * 80)
print("STARTING V3 TRAINING")
print("=" * 80)

print("\nEpochs: 60")
print("Batch size: 16")
print("Learning rate: 0.0001")


history = model.fit(

    X_train,

    y_train,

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
# SAVE TRAINING HISTORY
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

print("\n" + "=" * 80)
print("LOADING BEST V3 MODEL")
print("=" * 80)

best_model = tf.keras.models.load_model(
    BEST_MODEL
)


# ============================================================
# TEST
# ============================================================

print("\n" + "=" * 80)
print("TESTING BEST V3 MODEL")
print("=" * 80)


test_loss, test_accuracy = best_model.evaluate(

    X_test,

    y_test,

    verbose=1
)


print("\nTest Loss:")
print(test_loss)

print("\nTest Accuracy:")
print(test_accuracy)


# ============================================================
# PREDICTIONS
# ============================================================

print("\n" + "=" * 80)
print("GENERATING TEST PREDICTIONS")
print("=" * 80)


probabilities = best_model.predict(
    X_test,
    verbose=1
)


predictions = np.argmax(
    probabilities,
    axis=1
)


# ============================================================
# PREDICTION DISTRIBUTION
# ============================================================

print("\n" + "=" * 80)
print("PREDICTION DISTRIBUTION")
print("=" * 80)


for class_id in LABELS:

    count = np.sum(
        predictions == class_id
    )

    print(
        f"{CLASS_NAMES[class_id]:35s} "
        f"{count}"
    )


print("\n" + "=" * 80)
print("TRUE TEST DISTRIBUTION")
print("=" * 80)


for class_id in LABELS:

    count = np.sum(
        y_test == class_id
    )

    print(
        f"{CLASS_NAMES[class_id]:35s} "
        f"{count}"
    )


# ============================================================
# PREDICTION DATAFRAME
# ============================================================

prediction_df = test_df.copy()

prediction_df["true_class"] = y_test

prediction_df["predicted_class"] = predictions


prediction_df["true_class_name"] = [
    CLASS_NAMES[int(label)]
    for label in y_test
]


prediction_df["predicted_class_name"] = [
    CLASS_NAMES[int(label)]
    for label in predictions
]


# Add prediction confidence

prediction_df["prediction_confidence"] = np.max(
    probabilities,
    axis=1
)


# Add probability for every class

for class_id in LABELS:

    prediction_df[
        f"prob_{CLASS_NAMES[class_id]}"
    ] = probabilities[:, class_id]


prediction_df.to_csv(
    PREDICTION_FILE,
    index=False
)


# ============================================================
# METRICS
# ============================================================

print("\n" + "=" * 80)
print("DETAILED EVALUATION")
print("=" * 80)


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
    labels=LABELS,
    average="macro",
    zero_division=0
)


macro_recall = recall_score(
    y_test,
    predictions,
    labels=LABELS,
    average="macro",
    zero_division=0
)


macro_f1 = f1_score(
    y_test,
    predictions,
    labels=LABELS,
    average="macro",
    zero_division=0
)


weighted_f1 = f1_score(
    y_test,
    predictions,
    labels=LABELS,
    average="weighted",
    zero_division=0
)


print("\nBasic Metrics")
print("-" * 70)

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

print("\n" + "=" * 80)
print("CLASSIFICATION REPORT")
print("=" * 80)


report = classification_report(

    y_test,

    predictions,

    labels=LABELS,

    target_names=[
        CLASS_NAMES[i]
        for i in LABELS
    ],

    digits=4,

    zero_division=0
)


print(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 80)
print("CONFUSION MATRIX")
print("=" * 80)


cm = confusion_matrix(

    y_test,

    predictions,

    labels=LABELS
)


print(cm)

print("\nRows    = True Class")
print("Columns = Predicted Class")


print("\nClass mapping:")

for class_id in LABELS:

    print(
        f"{class_id} = {CLASS_NAMES[class_id]}"
    )


# ============================================================
# PER CLASS ACCURACY
# ============================================================

print("\n" + "=" * 80)
print("PER-CLASS ACCURACY")
print("=" * 80)


for class_id in LABELS:

    mask = (
        y_test == class_id
    )

    total = np.sum(mask)

    correct = np.sum(
        predictions[mask] == class_id
    )

    if total > 0:

        class_accuracy = (
            correct / total
        )

    else:

        class_accuracy = 0.0


    print(
        f"{CLASS_NAMES[class_id]:35s} "
        f"{class_accuracy:.4f} "
        f"({correct}/{total})"
    )


# ============================================================
# SAVE METRICS
# ============================================================

metrics = {

    "test_loss":
        test_loss,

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
        weighted_f1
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

correct_predictions = np.sum(
    predictions == y_test
)

incorrect_predictions = (
    len(y_test)
    -
    correct_predictions
)


print("\n" + "=" * 80)
print("V3 TRAINING COMPLETE")
print("=" * 80)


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


print("\n" + "=" * 80)
print("FILES CREATED")
print("=" * 80)

print("\n1.", BEST_MODEL)
print("2.", HISTORY_FILE)
print("3.", PREDICTION_FILE)
print("4.", METRICS_FILE)

print("\nDone.")