import os
import numpy as np
import pandas as pd
import scipy.io as sio
from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

METADATA_PATH = r"dataset_analysis\ptb\preprocessed\ptb_clean_metadata.csv"

OUTPUT_DIR = r"dataset_analysis\ptb\preprocessed"

X_OUTPUT = os.path.join(OUTPUT_DIR, "X_ptb.npy")
Y_OUTPUT = os.path.join(OUTPUT_DIR, "y_ptb.npy")
RECORD_OUTPUT = os.path.join(OUTPUT_DIR, "ptb_processed_records.csv")

TARGET_LENGTH = 5000

NUM_LEADS = 12


# ============================================================
# LOAD ECG FROM MAT FILE
# ============================================================

def load_ecg(mat_path):

    data = sio.loadmat(mat_path)

    # Try common MATLAB variable names
    if "val" in data:
        signal = data["val"]

    elif "ecg" in data:
        signal = data["ecg"]

    elif "data" in data:
        signal = data["data"]

    else:
        raise ValueError(
            f"No ECG signal variable found in {mat_path}. "
            f"Available variables: {list(data.keys())}"
        )

    signal = np.asarray(signal, dtype=np.float32)

    return signal


# ============================================================
# NORMALIZE ECG
# ============================================================

def normalize_signal(signal):

    signal = signal.astype(np.float32)

    mean = np.mean(signal, axis=1, keepdims=True)
    std = np.std(signal, axis=1, keepdims=True)

    std[std < 1e-8] = 1.0

    signal = (signal - mean) / std

    return signal


# ============================================================
# FIX SIGNAL LENGTH
# ============================================================

def fix_length(signal, target_length):

    current_length = signal.shape[1]

    if current_length > target_length:

        # Take the first target_length samples
        signal = signal[:, :target_length]

    elif current_length < target_length:

        padding = target_length - current_length

        signal = np.pad(
            signal,
            ((0, 0), (0, padding)),
            mode="constant"
        )

    return signal


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PTB ECG SIGNAL PREPROCESSING")
    print("=" * 70)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --------------------------------------------------------
    # Load metadata
    # --------------------------------------------------------

    df = pd.read_csv(METADATA_PATH)

    print("\nMetadata records:", len(df))

    X = []
    y = []
    processed_records = []

    failed_records = []

    # --------------------------------------------------------
    # Process each ECG
    # --------------------------------------------------------

    for _, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc="Processing ECGs"
    ):

        record = row["record"]
        mat_path = row["mat_file"]
        class_id = int(row["class_id"])

        try:

            # Load ECG
            signal = load_ecg(mat_path)

            # Ensure shape is leads x samples
            if signal.ndim != 2:
                raise ValueError(
                    f"Unexpected ECG dimensions: {signal.shape}"
                )

            # If samples x leads, transpose
            if signal.shape[0] != NUM_LEADS and signal.shape[1] == NUM_LEADS:
                signal = signal.T

            # Verify number of leads
            if signal.shape[0] != NUM_LEADS:
                raise ValueError(
                    f"Expected 12 leads but got {signal.shape}"
                )

            # Normalize
            signal = normalize_signal(signal)

            # Fix length
            signal = fix_length(
                signal,
                TARGET_LENGTH
            )

            # Convert to leads x samples
            X.append(signal)

            y.append(class_id)

            processed_records.append({
                "record": record,
                "class_id": class_id,
                "class_name": row["class_name"],
                "age": row["age"],
                "sex": row["sex"]
            })

        except Exception as e:

            failed_records.append({
                "record": record,
                "error": str(e)
            })

    # --------------------------------------------------------
    # Convert to numpy arrays
    # --------------------------------------------------------

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)

    print("\n" + "=" * 70)
    print("PREPROCESSING COMPLETE")
    print("=" * 70)

    print("\nX shape:", X.shape)
    print("y shape:", y.shape)

    print("\nSuccessful records:", len(X))
    print("Failed records:", len(failed_records))

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    np.save(X_OUTPUT, X)
    np.save(Y_OUTPUT, y)

    processed_df = pd.DataFrame(processed_records)

    processed_df.to_csv(
        RECORD_OUTPUT,
        index=False
    )

    print("\nSaved:")

    print(X_OUTPUT)
    print(Y_OUTPUT)
    print(RECORD_OUTPUT)

    # --------------------------------------------------------
    # Failed records
    # --------------------------------------------------------

    if failed_records:

        failed_path = os.path.join(
            OUTPUT_DIR,
            "ptb_failed_records.csv"
        )

        pd.DataFrame(
            failed_records
        ).to_csv(
            failed_path,
            index=False
        )

        print("\nFailed records saved to:")
        print(failed_path)


if __name__ == "__main__":
    main()