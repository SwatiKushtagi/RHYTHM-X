import os
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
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
# MIT-BIH CNN-BiLSTM TRAINING
# ============================================================

print("=" * 70)
print("MIT-BIH CNN-BiLSTM TRAINING")
print("=" * 70)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"S:\ECG_Multimodel"

TRAIN_CSV = os.path.join(
    BASE_DIR,
    "dataset_analysis",
    "mitbih",
    "splits",
    "mitbih_train.csv"
)

VAL_CSV = os.path.join(
    BASE_DIR,
    "dataset_analysis",
    "mitbih",
    "splits",
    "mitbih_validation.csv"
)

TEST_CSV = os.path.join(
    BASE_DIR,
    "dataset_analysis",
    "mitbih",
    "splits",
    "mitbih_test.csv"
)


# ============================================================
# MODEL OUTPUT DIRECTORY
# ============================================================

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models",
    "mitbih"
)

os.makedirs(MODEL_DIR, exist_ok=True)


BEST_MODEL = os.path.join(
    MODEL_DIR,
    "mitbih_cnn_bilstm_best.keras"
)

FINAL_MODEL = os.path.join(
    MODEL_DIR,
    "mitbih_cnn_bilstm_final.keras"
)

HISTORY_FILE = os.path.join(
    MODEL_DIR,
    "mitbih_training_history.csv"
)


# ============================================================
# TRAINING PARAMETERS
# ============================================================

BATCH_SIZE = 128
EPOCHS = 30
RANDOM_SEED = 42


np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# ============================================================
# CLASS DEFINITIONS
# ============================================================

CLASS_NAMES = [
    "Normal",
    "Supraventricular",
    "Ventricular",
    "Fusion",
    "Other"
]


CLASS_TO_ID = {
    "Normal": 0,
    "Supraventricular": 1,
    "Ventricular": 2,
    "Fusion": 3,
    "Other": 4
}


NUM_CLASSES = len(CLASS_NAMES)


# ============================================================
# CHECK FILES
# ============================================================

print("\nChecking dataset files...")

required_files = [
    TRAIN_CSV,
    VAL_CSV,
    TEST_CSV
]

for file_path in required_files:

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"\nRequired file not found:\n{file_path}"
        )

    print("[OK]", file_path)


# ============================================================
# LOAD METADATA
# ============================================================

print("\nLoading metadata...")

train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)
test_df = pd.read_csv(TEST_CSV)


print("\nTraining samples  :", len(train_df))
print("Validation samples:", len(val_df))
print("Testing samples   :", len(test_df))


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

print("\nChecking columns...")

required_columns = [
    "class",
    "signal_file"
]

for column in required_columns:

    if column not in train_df.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )

    print("[OK]", column)


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\nTraining class distribution:")
print(train_df["class"].value_counts())

print("\nValidation class distribution:")
print(val_df["class"].value_counts())

print("\nTesting class distribution:")
print(test_df["class"].value_counts())


# ============================================================
# LOAD SIGNALS
# ============================================================

def load_signals(df, name):

    print("\n" + "-" * 70)
    print(f"Loading {name} signals...")
    print("-" * 70)

    X = []
    y = []

    total = len(df)

    for i, (_, row) in enumerate(
        df.iterrows(),
        start=1
    ):

        # ----------------------------------------------------
        # Get signal path
        # ----------------------------------------------------

        signal_path = row["signal_file"]

        # ----------------------------------------------------
        # Get class
        # ----------------------------------------------------

        label = row["class"]

        # ----------------------------------------------------
        # Check class
        # ----------------------------------------------------

        if label not in CLASS_TO_ID:

            raise ValueError(
                f"Unknown class '{label}' "
                f"at row {i}"
            )

        # ----------------------------------------------------
        # Check signal file
        # ----------------------------------------------------

        if not os.path.exists(signal_path):

            raise FileNotFoundError(
                f"\nSignal file not found:\n"
                f"{signal_path}"
            )

        # ----------------------------------------------------
        # Load numpy signal
        # ----------------------------------------------------

        signal = np.load(
            signal_path
        )

        # ----------------------------------------------------
        # Check signal shape
        # ----------------------------------------------------

        if signal.shape != (360,):

            raise ValueError(
                f"\nUnexpected signal shape "
                f"{signal.shape}\n"
                f"Expected: (360,)\n"
                f"File: {signal_path}"
            )

        # ----------------------------------------------------
        # Convert signal
        # ----------------------------------------------------

        signal = signal.astype(
            np.float32
        )

        X.append(signal)

        y.append(
            CLASS_TO_ID[label]
        )

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if i % 5000 == 0:

            print(
                f"Loaded {i:,} / {total:,}"
            )

    # --------------------------------------------------------
    # Convert to numpy arrays
    # --------------------------------------------------------

    X = np.asarray(
        X,
        dtype=np.float32
    )

    y = np.asarray(
        y,
        dtype=np.int32
    )

    print(
        f"\n{name} signals loaded successfully."
    )

    print(
        f"{name} X shape: {X.shape}"
    )

    print(
        f"{name} y shape: {y.shape}"
    )

    return X, y


# ============================================================
# LOAD TRAINING DATA
# ============================================================

X_train, y_train = load_signals(
    train_df,
    "Training"
)


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

X_val, y_val = load_signals(
    val_df,
    "Validation"
)


# ============================================================
# LOAD TEST DATA
# ============================================================

X_test, y_test = load_signals(
    test_df,
    "Testing"
)


# ============================================================
# ADD CHANNEL DIMENSION
# ============================================================

print("\nAdding CNN channel dimension...")

X_train = X_train[..., np.newaxis]

X_val = X_val[..., np.newaxis]

X_test = X_test[..., np.newaxis]


print("\nFinal input shapes:")

print(
    "X_train:",
    X_train.shape
)

print(
    "X_val  :",
    X_val.shape
)

print(
    "X_test :",
    X_test.shape
)


# ============================================================
# VERIFY LABELS
# ============================================================

print("\nLabel verification...")

print(
    "Training labels:",
    np.unique(y_train)
)

print(
    "Validation labels:",
    np.unique(y_val)
)

print(
    "Testing labels:",
    np.unique(y_test)
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

print("\nCalculating class weights...")

classes_present = np.unique(
    y_train
)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes_present,
    y=y_train
)


class_weights = {}

for class_id, weight in zip(
    classes_present,
    weights
):

    class_weights[int(class_id)] = float(
        weight
    )


print("\nClass weights:")

for class_id in sorted(
    class_weights.keys()
):

    print(
        f"{class_id} - "
        f"{CLASS_NAMES[class_id]}: "
        f"{class_weights[class_id]:.4f}"
    )


# ============================================================
# BUILD CNN-BiLSTM MODEL
# ============================================================

print("\n" + "=" * 70)
print("BUILDING CNN-BiLSTM MODEL")
print("=" * 70)


model = Sequential([

    # --------------------------------------------------------
    # Input
    # --------------------------------------------------------

    Input(
        shape=(360, 1)
    ),

    # --------------------------------------------------------
    # CNN Block 1
    # --------------------------------------------------------

    Conv1D(
        filters=64,
        kernel_size=7,
        padding="same",
        activation="relu"
    ),

    BatchNormalization(),

    MaxPooling1D(
        pool_size=2
    ),

    Dropout(
        0.20
    ),

    # --------------------------------------------------------
    # CNN Block 2
    # --------------------------------------------------------

    Conv1D(
        filters=128,
        kernel_size=5,
        padding="same",
        activation="relu"
    ),

    BatchNormalization(),

    MaxPooling1D(
        pool_size=2
    ),

    Dropout(
        0.20
    ),

    # --------------------------------------------------------
    # CNN Block 3
    # --------------------------------------------------------

    Conv1D(
        filters=256,
        kernel_size=3,
        padding="same",
        activation="relu"
    ),

    BatchNormalization(),

    MaxPooling1D(
        pool_size=2
    ),

    Dropout(
        0.25
    ),

    # --------------------------------------------------------
    # BiLSTM 1
    # --------------------------------------------------------

    Bidirectional(
        LSTM(
            128,
            return_sequences=True
        )
    ),

    Dropout(
        0.30
    ),

    # --------------------------------------------------------
    # BiLSTM 2
    # --------------------------------------------------------

    Bidirectional(
        LSTM(
            64,
            return_sequences=False
        )
    ),

    Dropout(
        0.30
    ),

    # --------------------------------------------------------
    # Dense layer
    # --------------------------------------------------------

    Dense(
        64,
        activation="relu"
    ),

    Dropout(
        0.30
    ),

    # --------------------------------------------------------
    # Output layer
    # --------------------------------------------------------

    Dense(
        NUM_CLASSES,
        activation="softmax"
    )
])


# ============================================================
# COMPILE MODEL
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=[
        "accuracy"
    ]
)


# ============================================================
# MODEL SUMMARY
# ============================================================

print("\nModel architecture:")

model.summary()


# ============================================================
# CALLBACKS
# ============================================================

checkpoint = ModelCheckpoint(

    filepath=BEST_MODEL,

    monitor="val_loss",

    save_best_only=True,

    mode="min",

    verbose=1
)


early_stopping = EarlyStopping(

    monitor="val_loss",

    patience=7,

    mode="min",

    restore_best_weights=True,

    verbose=1
)


reduce_lr = ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=3,

    min_lr=1e-6,

    mode="min",

    verbose=1
)


# ============================================================
# START TRAINING
# ============================================================

print("\n" + "=" * 70)
print("STARTING TRAINING")
print("=" * 70)

print(
    f"\nEpochs    : {EPOCHS}"
)

print(
    f"Batch size: {BATCH_SIZE}"
)

print(
    f"Classes   : {NUM_CLASSES}"
)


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
        checkpoint,
        early_stopping,
        reduce_lr
    ],

    verbose=1
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

print("\nSaving final model...")

model.save(
    FINAL_MODEL
)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

print(
    "Saving training history..."
)

history_df = pd.DataFrame(
    history.history
)

history_df.to_csv(
    HISTORY_FILE,
    index=False
)


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)


test_loss, test_accuracy = model.evaluate(

    X_test,

    y_test,

    batch_size=BATCH_SIZE,

    verbose=1
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("TRAINING COMPLETED")
print("=" * 70)


print(
    "\nTest Loss:"
)

print(
    f"{test_loss:.6f}"
)


print(
    "\nTest Accuracy:"
)

print(
    f"{test_accuracy * 100:.2f}%"
)


# ============================================================
# OUTPUT FILES
# ============================================================

print("\nBest model:")
print(
    BEST_MODEL
)


print("\nFinal model:")
print(
    FINAL_MODEL
)


print("\nTraining history:")
print(
    HISTORY_FILE
)


# ============================================================
# CLASS LIST
# ============================================================

print("\nClass mapping:")

for class_id, class_name in enumerate(
    CLASS_NAMES
):

    print(
        f"{class_id}: {class_name}"
    )


print("\n" + "=" * 70)
print("NEXT STEP: MODEL EVALUATION")
print("=" * 70)

print(
    "\nWe will next generate:"
)

print(
    "1. Classification Report"
)

print(
    "2. Confusion Matrix"
)

print(
    "3. Precision"
)

print(
    "4. Recall"
)

print(
    "5. F1 Score"
)

print(
    "6. ROC Curve"
)

print(
    "7. ROC-AUC"
)