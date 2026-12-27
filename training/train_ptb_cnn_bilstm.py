import os
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models, callbacks
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"S:\ECG_Multimodel"

DATA_DIR = os.path.join(
    BASE_DIR,
    "dataset_analysis",
    "ptb",
    "preprocessed"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

X_PATH = os.path.join(DATA_DIR, "X_ptb_final.npy")
Y_PATH = os.path.join(DATA_DIR, "y_ptb_final.npy")

TRAIN_META = os.path.join(DATA_DIR, "train_metadata.csv")
VAL_META = os.path.join(DATA_DIR, "val_metadata.csv")
TEST_META = os.path.join(DATA_DIR, "test_metadata.csv")

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ptb_cnn_bilstm_best.keras"
)


# ============================================================
# SETTINGS
# ============================================================

NUM_CLASSES = 4
NUM_LEADS = 12
SIGNAL_LENGTH = 5000

BATCH_SIZE = 16
EPOCHS = 50

SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("PTB CNN-BiLSTM TRAINING")
print("=" * 70)

print("\nLoading arrays...")

X = np.load(X_PATH)
y = np.load(Y_PATH)

print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nClasses:")
print(np.unique(y, return_counts=True))


# ============================================================
# LOAD SPLIT METADATA
# ============================================================

train_df = pd.read_csv(TRAIN_META)
val_df = pd.read_csv(VAL_META)
test_df = pd.read_csv(TEST_META)

print("\nSplit sizes:")
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))


# ============================================================
# GET RECORD ORDER
# ============================================================

# The preprocessing file keeps the record order.
processed_df = pd.read_csv(
    os.path.join(DATA_DIR, "ptb_processed_records.csv")
)

print("\nProcessed records:", len(processed_df))


# ============================================================
# CREATE RECORD -> INDEX MAPPING
# ============================================================

record_to_index = {
    str(record): i
    for i, record in enumerate(processed_df["record"])
}


# ============================================================
# GET INDICES FOR EACH SPLIT
# ============================================================

train_indices = [
    record_to_index[str(record)]
    for record in train_df["record"]
    if str(record) in record_to_index
]

val_indices = [
    record_to_index[str(record)]
    for record in val_df["record"]
    if str(record) in record_to_index
]

test_indices = [
    record_to_index[str(record)]
    for record in test_df["record"]
    if str(record) in record_to_index
]


print("\nIndices:")
print("Train indices:", len(train_indices))
print("Validation indices:", len(val_indices))
print("Test indices:", len(test_indices))


# ============================================================
# SPLIT ARRAYS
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

# Current shape:
# (samples, leads, signal_length)
#
# Keras Conv1D expects:
# (samples, signal_length, channels)

X_train = np.transpose(X_train, (0, 2, 1))
X_val = np.transpose(X_val, (0, 2, 1))
X_test = np.transpose(X_test, (0, 2, 1))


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

for cls, weight in class_weights.items():
    print(f"Class {cls}: {weight:.4f}")


# ============================================================
# BUILD CNN-BiLSTM MODEL
# ============================================================

def build_model():

    inputs = layers.Input(
        shape=(SIGNAL_LENGTH, NUM_LEADS),
        name="ecg_input"
    )

    # --------------------------------------------------------
    # CNN BLOCK 1
    # --------------------------------------------------------

    x = layers.Conv1D(
        filters=32,
        kernel_size=7,
        padding="same",
        activation="relu"
    )(inputs)

    x = layers.BatchNormalization()(x)

    x = layers.MaxPooling1D(
        pool_size=2
    )(x)

    x = layers.Dropout(0.2)(x)


    # --------------------------------------------------------
    # CNN BLOCK 2
    # --------------------------------------------------------

    x = layers.Conv1D(
        filters=64,
        kernel_size=5,
        padding="same",
        activation="relu"
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.MaxPooling1D(
        pool_size=2
    )(x)

    x = layers.Dropout(0.2)(x)


    # --------------------------------------------------------
    # CNN BLOCK 3
    # --------------------------------------------------------

    x = layers.Conv1D(
        filters=128,
        kernel_size=3,
        padding="same",
        activation="relu"
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.MaxPooling1D(
        pool_size=2
    )(x)

    x = layers.Dropout(0.25)(x)


    # --------------------------------------------------------
    # BiLSTM
    # --------------------------------------------------------

    x = layers.Bidirectional(
        layers.LSTM(
            64,
            return_sequences=True
        )
    )(x)

    x = layers.Dropout(0.3)(x)


    # --------------------------------------------------------
    # SECOND BiLSTM
    # --------------------------------------------------------

    x = layers.Bidirectional(
        layers.LSTM(
            32,
            return_sequences=False
        )
    )(x)

    x = layers.Dropout(0.3)(x)


    # --------------------------------------------------------
    # DENSE
    # --------------------------------------------------------

    x = layers.Dense(
        64,
        activation="relu"
    )(x)

    x = layers.Dropout(0.3)(x)


    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="prediction"
    )(x)


    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="PTB_CNN_BiLSTM"
    )

    return model


# ============================================================
# CREATE MODEL
# ============================================================

model = build_model()

model.summary()


# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0005
    ),

    loss="sparse_categorical_crossentropy",

    metrics=[
        "accuracy"
    ]
)


# ============================================================
# CALLBACKS
# ============================================================

early_stopping = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True,
    verbose=1
)


reduce_lr = callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)


checkpoint = callbacks.ModelCheckpoint(
    BEST_MODEL_PATH,
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)


# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 70)
print("STARTING TRAINING")
print("=" * 70)

history = model.fit(

    X_train,
    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    class_weight=class_weights,

    callbacks=[
        early_stopping,
        reduce_lr,
        checkpoint
    ],

    verbose=1
)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(
    history.history
)

history_path = os.path.join(
    MODEL_DIR,
    "ptb_training_history.csv"
)

history_df.to_csv(
    history_path,
    index=False
)


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("TESTING BEST MODEL")
print("=" * 70)

best_model = tf.keras.models.load_model(
    BEST_MODEL_PATH
)

test_loss, test_accuracy = best_model.evaluate(
    X_test,
    y_test,
    batch_size=BATCH_SIZE,
    verbose=1
)

print("\nTest Loss:", test_loss)
print("Test Accuracy:", test_accuracy)


# ============================================================
# SAVE TEST DATA
# ============================================================

np.save(
    os.path.join(MODEL_DIR, "X_test_ptb.npy"),
    X_test
)

np.save(
    os.path.join(MODEL_DIR, "y_test_ptb.npy"),
    y_test
)


print("\n" + "=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)

print("\nBest model:")
print(BEST_MODEL_PATH)

print("\nHistory:")
print(history_path)