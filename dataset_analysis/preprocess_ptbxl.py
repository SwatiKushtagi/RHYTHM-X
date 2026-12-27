from pathlib import Path
import pandas as pd
import numpy as np
import wfdb
import sys


# ============================================================
# PTB-XL PREPROCESSING
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PTBXL_ROOT = Path(r"S:\ptb-xl")

LABEL_FILE = (
    PROJECT_ROOT
    / "dataset_analysis"
    / "ptbxl"
    / "ptbxl_training_labels.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "dataset_analysis"
    / "ptbxl"
    / "preprocessed"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 70)
print("PTB-XL PREPROCESSING")
print("=" * 70)

print("\nProject:")
print(PROJECT_ROOT)

print("\nPTB-XL:")
print(PTBXL_ROOT)

print("\nLabel file:")
print(LABEL_FILE)


# ============================================================
# CHECK FILES
# ============================================================

if not PTBXL_ROOT.exists():
    print("\nERROR: PTB-XL folder not found.")
    sys.exit(1)

if not LABEL_FILE.exists():
    print("\nERROR: Training label file not found.")
    print("Expected:")
    print(LABEL_FILE)
    sys.exit(1)


# ============================================================
# LOAD LABELS
# ============================================================

print("\n" + "=" * 70)
print("LOADING LABELS")
print("=" * 70)

df = pd.read_csv(LABEL_FILE)

print(f"\nTotal records: {len(df)}")

print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# REQUIRED COLUMNS
# ============================================================

required = [
    "ecg_id",
    "filename_lr",
    "class"
]

for column in required:

    if column not in df.columns:
        print(f"\nERROR: Missing column: {column}")
        sys.exit(1)

print("\n[OK] Required columns found.")


# ============================================================
# CLASS INFORMATION
# ============================================================

print("\nClass distribution:")

print(
    df["class"]
    .value_counts()
    .to_string()
)


# ============================================================
# SELECT A SMALL SAMPLE
# ============================================================

SAMPLES_TO_PROCESS = 10

sample_df = df.head(SAMPLES_TO_PROCESS).copy()

print("\n" + "=" * 70)
print("TESTING ECG WAVEFORM LOADING")
print("=" * 70)

print(
    f"\nProcessing first {len(sample_df)} ECG records."
)


# ============================================================
# ECG PREPROCESSING FUNCTION
# ============================================================

def preprocess_ecg(signal):

    """
    Basic ECG preprocessing.

    Input:
        signal -> numpy array of shape
                  (samples, leads)

    Output:
        normalized signal
    """

    signal = np.asarray(signal, dtype=np.float32)

    # Replace NaN and infinite values
    signal = np.nan_to_num(
        signal,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    # Normalize each lead independently
    mean = np.mean(
        signal,
        axis=0,
        keepdims=True
    )

    std = np.std(
        signal,
        axis=0,
        keepdims=True
    )

    # Avoid division by zero
    std[std < 1e-8] = 1.0

    signal = (signal - mean) / std

    return signal.astype(np.float32)


# ============================================================
# LOAD ECG RECORDS
# ============================================================

processed_signals = []
processed_labels = []
processed_ids = []

errors = []

for index, row in sample_df.iterrows():

    ecg_id = int(row["ecg_id"])

    filename = str(row["filename_lr"])

    print(
        f"\n[{index + 1}/{len(sample_df)}] "
        f"ECG ID: {ecg_id}"
    )

    print(f"Record: {filename}")

    try:

        # ----------------------------------------------------
        # Remove extension if present
        # ----------------------------------------------------

        record_path = PTBXL_ROOT / filename

        # ----------------------------------------------------
        # Read WFDB record
        # ----------------------------------------------------

        record = wfdb.rdrecord(
            str(record_path)
        )

        signal = record.p_signal

        print(
            f"Original shape: {signal.shape}"
        )

        print(
            f"Sampling frequency: "
            f"{record.fs} Hz"
        )

        print(
            f"Number of leads: "
            f"{signal.shape[1]}"
        )

        # ----------------------------------------------------
        # Validate 12-lead ECG
        # ----------------------------------------------------

        if signal.ndim != 2:

            raise ValueError(
                f"Unexpected signal dimensions: "
                f"{signal.ndim}"
            )

        if signal.shape[1] != 12:

            raise ValueError(
                f"Expected 12 leads, "
                f"found {signal.shape[1]}"
            )

        # ----------------------------------------------------
        # Preprocess
        # ----------------------------------------------------

        processed = preprocess_ecg(
            signal
        )

        print(
            f"Processed shape: "
            f"{processed.shape}"
        )

        print(
            f"Mean: {processed.mean():.6f}"
        )

        print(
            f"Std: {processed.std():.6f}"
        )

        # ----------------------------------------------------
        # Store
        # ----------------------------------------------------

        processed_signals.append(
            processed
        )

        processed_labels.append(
            row["class"]
        )

        processed_ids.append(
            ecg_id
        )

    except Exception as e:

        print(
            f"ERROR: {e}"
        )

        errors.append(
            {
                "ecg_id": ecg_id,
                "error": str(e)
            }
        )


# ============================================================
# SAVE TEST DATA
# ============================================================

print("\n" + "=" * 70)
print("SAVING PREPROCESSED DATA")
print("=" * 70)

if len(processed_signals) > 0:

    signals_array = np.stack(
        processed_signals
    )

    labels_array = np.array(
        processed_labels
    )

    ids_array = np.array(
        processed_ids
    )

    signal_file = (
        OUTPUT_DIR
        / "ptbxl_test_signals.npy"
    )

    label_file = (
        OUTPUT_DIR
        / "ptbxl_test_labels.npy"
    )

    id_file = (
        OUTPUT_DIR
        / "ptbxl_test_ids.npy"
    )

    np.save(
        signal_file,
        signals_array
    )

    np.save(
        label_file,
        labels_array
    )

    np.save(
        id_file,
        ids_array
    )

    print(
        f"\nSignals saved: {signal_file}"
    )

    print(
        f"Labels saved: {label_file}"
    )

    print(
        f"IDs saved: {id_file}"
    )

    print(
        f"\nFinal signal array shape: "
        f"{signals_array.shape}"
    )


# ============================================================
# ERROR REPORT
# ============================================================

if errors:

    error_file = (
        OUTPUT_DIR
        / "preprocessing_errors.csv"
    )

    pd.DataFrame(errors).to_csv(
        error_file,
        index=False
    )

    print(
        f"\nErrors saved to:"
    )

    print(error_file)

else:

    print(
        "\nNo preprocessing errors."
    )


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("PTB-XL PREPROCESSING TEST COMPLETED")
print("=" * 70)

print(
    f"\nSuccessfully processed: "
    f"{len(processed_signals)}"
)

print(
    f"Errors: "
    f"{len(errors)}"
)

print(
    f"\nOutput directory:"
)

print(OUTPUT_DIR)