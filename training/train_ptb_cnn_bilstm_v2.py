import os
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
    Dense
)
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

BASE = r"dataset_analysis\ptb\preprocessed"

X_PATH = os.path.join(
    BASE,
    "X_ptb_normalized.npy"
)

Y_PATH = os.path.join(
    BASE,
    "y_ptb_final.npy"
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

MODEL_DIR = r"models"

os.makedirs(MODEL_DIR, exist_ok=True)

BEST_MODEL = os.path.join(
    MODEL_DIR,
    "ptb_cnn_bilstm_v2_best.keras"
)

HISTORY_FILE = os.path.join(
    MODEL_DIR,
    "ptb_training_history_v2.csv"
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


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PTB CNN-BiLSTM V2 TRAINING")
print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading normalized arrays...")

X = np.load(X_PATH)
y = np.load(Y_PATH)

print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nClasses:")
print(np.unique(y, return_counts=True))


# ============================================================
# LOAD SPLITS
# ============================================================

train_df = pd.read_csv(TRAIN_META)
val_df = pd.read_csv(VAL_META)
test_df = pd.read_csv(TEST_META)

print("\nSplit sizes:")
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))


# ============================================================
# RECORD ORDER
# ============================================================

processed_path = os.path.join(
    BASE,
    "ptb_processed_records.csv"
)

processed_df = pd.read_csv(processed_path)

print("\nProcessed records:", len(processed_df))


# ============================================================
# BUILD RECORD -> INDEX MAPPING
# ============================================================

record_to_index = {
    str(record): i
    for i, record in enumerate(processed_df["record"])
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

    return np.array(indices, dtype=np.int64)


train_indices = get_indices(train_df)
val_indices = get_indices(val_df)
test_indices = get_indices(test_df)


print("\nIndices:")
print("Train indices:", len(train_indices))
print("Validation indices:", len(val_indices))
print("Test indices:", len(test_indices))


# ============================================================
# CREATE SPLITS
# ============================================================

X_train = X[train_indices]
y_train = y[train_indices]

X_val = X[val_indices]
y_val = y[val_indices]

X_test = X[test_indices]
y_test = y[test_indices]


print("\nFinal split shapes:")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)


# ============================================================
# TRANSPOSE
# ============================================================

# Current:
# (samples, leads, time)

# CNN/LSTM expects:
# (samples, time, leads)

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


# ============================================================
# CLASS WEIGHTS
# ============================================================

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


print("\nClass weights:")

for cls in sorted(class_weights):

    print(
        f"Class {cls}: "
        f"{class_weights[cls]:.4f} "
        f"({CLASS_NAMES[cls]})"
    )


# ============================================================
# MODEL
# ============================================================

inputs = Input(
    shape=(5000, 12),
    name="ecg_input"
)


# ------------------------------------------------------------
# CNN BLOCK 1
# ------------------------------------------------------------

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

x = Dropout(0.20)(x)


# ------------------------------------------------------------
# CNN BLOCK 2
# ------------------------------------------------------------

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

x = Dropout(0.20)(x)


# ------------------------------------------------------------
# CNN BLOCK 3
# ------------------------------------------------------------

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

x = Dropout(0.25)(x)


# ------------------------------------------------------------
# BiLSTM 1
# ------------------------------------------------------------

x = Bidirectional(
    LSTM(
        64,
        return_sequences=True
    )
)(x)

x = Dropout(0.30)(x)


# ------------------------------------------------------------
# BiLSTM 2
# ------------------------------------------------------------

x = Bidirectional(
    LSTM(
        32,
        return_sequences=False
    )
)(x)

x = Dropout(0.30)(x)


# ------------------------------------------------------------
# Dense
# ------------------------------------------------------------

x = Dense(
    64,
    activation="relu"
)(x)

x = Dropout(0.30)(x)


# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

outputs = Dense(
    4,
    activation="softmax",
    name="prediction"
)(x)


model = Model(
    inputs=inputs,
    outputs=outputs,
    name="PTB_CNN_BiLSTM_V2"
)


# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=2e-4
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


print("\n")
model.summary()


# ============================================================
# CALLBACKS
# ============================================================

checkpoint = ModelCheckpoint(
    BEST_MODEL,
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)


early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True,
    verbose=1
)


reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)


# ============================================================
# TRAIN
# ============================================================

print("\n")
print("=" * 70)
print("STARTING V2 TRAINING")
print("=" * 70)


history = model.fit(
    X_train,
    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=50,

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
# TEST
# ============================================================

print("\n")
print("=" * 70)
print("TESTING BEST V2 MODEL")
print("=" * 70)


best_model = tf.keras.models.load_model(
    BEST_MODEL
)


test_loss, test_accuracy = best_model.evaluate(
    X_test,
    y_test,
    verbose=1
)


print("\nTest Loss:", test_loss)
print("Test Accuracy:", test_accuracy)


# ============================================================
# PREDICTIONS
# ============================================================

probabilities = best_model.predict(
    X_test,
    verbose=1
)

predictions = np.argmax(
    probabilities,
    axis=1
)


prediction_df = test_df.copy()

prediction_df["true_class"] = y_test
prediction_df["predicted_class"] = predictions

prediction_df["true_class_name"] = [
    CLASS_NAMES[int(x)]
    for x in y_test
]

prediction_df["predicted_class_name"] = [
    CLASS_NAMES[int(x)]
    for x in predictions
]

prediction_path = os.path.join(
    MODEL_DIR,
    "ptb_predictions_v2.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("V2 TRAINING COMPLETE")
print("=" * 70)

print("\nBest model:")
print(BEST_MODEL)

print("\nHistory:")
print(HISTORY_FILE)

print("\nPredictions:")
print(prediction_path)

print("\nTest accuracy:")
print(test_accuracy)