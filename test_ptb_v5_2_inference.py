import os
import numpy as np
import pandas as pd
import scipy.io as sio
import tensorflow as tf


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = r"models\ptb_cnn_bilstm_v5_2_best.keras"

BASE_DIR = r"dataset_analysis\ptb\preprocessed"

METADATA_PATH = os.path.join(
    BASE_DIR,
    "ptb_clean_metadata.csv"
)

PREDICTIONS_PATH = r"models\ptb_predictions_v5_2.csv"

TARGET_LENGTH = 5000
NUM_LEADS = 12


# ============================================================
# LOAD ECG
# ============================================================

def load_ecg(mat_path):

    data = sio.loadmat(mat_path)

    if "val" in data:
        signal = data["val"]

    elif "ecg" in data:
        signal = data["ecg"]

    elif "data" in data:
        signal = data["data"]

    else:
        raise ValueError(
            f"No ECG signal variable found.\n"
            f"Available variables: {list(data.keys())}"
        )

    signal = np.asarray(signal, dtype=np.float32)

    return signal


# ============================================================
# NORMALIZATION #1
# Same as preprocess_ptb_signals.py
# ============================================================

def normalize_signal(signal):

    signal = signal.astype(np.float32)

    mean = np.mean(
        signal,
        axis=1,
        keepdims=True
    )

    std = np.std(
        signal,
        axis=1,
        keepdims=True
    )

    std[std < 1e-8] = 1.0

    signal = (signal - mean) / std

    return signal


# ============================================================
# FIX LENGTH
# Same as preprocess_ptb_signals.py
# ============================================================

def fix_length(signal):

    current_length = signal.shape[1]

    if current_length > TARGET_LENGTH:

        signal = signal[:, :TARGET_LENGTH]

    elif current_length < TARGET_LENGTH:

        padding = TARGET_LENGTH - current_length

        signal = np.pad(
            signal,
            ((0, 0), (0, padding)),
            mode="constant"
        )

    return signal


# ============================================================
# NORMALIZATION #2
# Same as normalize_ptb.py
# ============================================================

def normalize_ptb_final(signal):

    mean = np.mean(
        signal,
        axis=1,
        keepdims=True
    )

    std = np.std(
        signal,
        axis=1,
        keepdims=True
    )

    std = np.where(
        std < 1e-8,
        1.0,
        std
    )

    signal = (signal - mean) / std

    return signal.astype(np.float32)


# ============================================================
# PREPROCESS
# ============================================================

def preprocess(mat_path):

    print("\nLoading:")
    print(mat_path)

    signal = load_ecg(mat_path)

    print("Raw shape:", signal.shape)

    # Ensure leads x samples
    if (
        signal.ndim != 2
    ):
        raise ValueError(
            f"Unexpected ECG dimensions: {signal.shape}"
        )

    if (
        signal.shape[0] != NUM_LEADS
        and signal.shape[1] == NUM_LEADS
    ):
        signal = signal.T

    if signal.shape[0] != NUM_LEADS:

        raise ValueError(
            f"Expected 12 leads, got {signal.shape}"
        )

    print("After lead orientation:", signal.shape)

    # --------------------------------------------------------
    # FIRST NORMALIZATION
    # --------------------------------------------------------

    signal = normalize_signal(signal)

    print(
        "After normalization #1:",
        signal.shape
    )

    # --------------------------------------------------------
    # CROP / PAD
    # --------------------------------------------------------

    signal = fix_length(signal)

    print(
        "After crop/pad:",
        signal.shape
    )

    # --------------------------------------------------------
    # SECOND NORMALIZATION
    # --------------------------------------------------------

    signal = normalize_ptb_final(signal)

    print(
        "After normalization #2:",
        signal.shape
    )

    # --------------------------------------------------------
    # TRANSPOSE FOR MODEL
    # --------------------------------------------------------

    signal = np.transpose(
        signal,
        (1, 0)
    )

    print(
        "Final model input:",
        signal.shape
    )

    return signal


# ============================================================
# MAIN TEST
# ============================================================

def main():

    print("=" * 70)
    print("PTB CNN-BiLSTM V5.2 INFERENCE VERIFICATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Load metadata
    # --------------------------------------------------------

    metadata = pd.read_csv(METADATA_PATH)

    # --------------------------------------------------------
    # Test known record
    # --------------------------------------------------------

    TEST_RECORD = "S0545"

    row = metadata[
        metadata["record"].astype(str) == TEST_RECORD
    ]

    if len(row) != 1:

        raise ValueError(
            f"Could not uniquely find {TEST_RECORD}"
        )

    row = row.iloc[0]

    mat_path = row["mat_file"]

    print("\nTest record:", TEST_RECORD)
    print("True class:", row["class_id"])
    print("True class name:", row["class_name"])

    # --------------------------------------------------------
    # Preprocess
    # --------------------------------------------------------

    X = preprocess(mat_path)

    # Add batch dimension
    X = np.expand_dims(
        X,
        axis=0
    )

    print(
        "\nBatch input shape:",
        X.shape
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print("\nLoading V5.2 model...")

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print("Model loaded successfully.")

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    probability_mi = float(
        model.predict(
            X,
            verbose=0
        )[0][0]
    )

    probability_non_mi = 1.0 - probability_mi

    predicted_class = (
        1
        if probability_mi >= 0.5
        else 0
    )

    predicted_name = (
        "Myocardial Infarction"
        if predicted_class == 1
        else "Non-Myocardial Infarction"
    )

    # --------------------------------------------------------
    # Print our result
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("OUR INFERENCE RESULT")
    print("=" * 70)

    print(
        f"Probability Non-MI : {probability_non_mi:.6f}"
    )

    print(
        f"Probability MI     : {probability_mi:.6f}"
    )

    print(
        f"Predicted class    : {predicted_class}"
    )

    print(
        f"Prediction         : {predicted_name}"
    )

    # --------------------------------------------------------
    # Load stored prediction
    # --------------------------------------------------------

    predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    stored = predictions[
        predictions["record"].astype(str) == TEST_RECORD
    ]

    if len(stored) == 1:

        stored = stored.iloc[0]

        print("\n" + "=" * 70)
        print("STORED V5.2 RESULT")
        print("=" * 70)

        print(
            f"Stored Non-MI     : "
            f"{stored['probability_non_mi']:.6f}"
        )

        print(
            f"Stored MI         : "
            f"{stored['probability_mi']:.6f}"
        )

        print(
            f"Stored prediction : "
            f"{stored['predicted_class_name']}"
        )

        # ----------------------------------------------------
        # Difference
        # ----------------------------------------------------

        mi_difference = abs(
            probability_mi
            - float(stored["probability_mi"])
        )

        print("\n" + "=" * 70)
        print("COMPARISON")
        print("=" * 70)

        print(
            f"MI probability difference: "
            f"{mi_difference:.8f}"
        )

        if mi_difference < 1e-5:

            print(
                "\nRESULT: EXACT MATCH"
            )

        elif mi_difference < 1e-3:

            print(
                "\nRESULT: VERY CLOSE MATCH"
            )

        elif mi_difference < 1e-2:

            print(
                "\nRESULT: CLOSE BUT DIFFERENT"
            )

        else:

            print(
                "\nRESULT: PIPELINE DOES NOT MATCH"
            )

    else:

        print(
            "\nNo stored prediction found for",
            TEST_RECORD
        )


if __name__ == "__main__":
    main()