from pathlib import Path
import sys
import numpy as np
import pandas as pd
import wfdb
import json
import time


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PTBXL_DIR = Path(r"S:\ptb-xl")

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
    / "full"
)

SIGNAL_DIR = OUTPUT_DIR / "signals"

CHUNK_SIZE = 500

TARGET_FS = 100
EXPECTED_SAMPLES = 1000
EXPECTED_LEADS = 12


# ============================================================
# FUNCTIONS
# ============================================================

def normalize_ecg(signal):
    """
    Normalize one ECG recording.

    Input:
        signal shape = (1000, 12)

    Output:
        normalized signal shape = (1000, 12)
    """

    signal = signal.astype(np.float32)

    mean = np.mean(signal)

    std = np.std(signal)

    if std == 0 or np.isnan(std):
        return np.zeros_like(signal)

    signal = (signal - mean) / std

    return signal.astype(np.float32)


def load_ecg(record_path):
    """
    Read one PTB-XL WFDB record.
    """

    record = wfdb.rdrecord(str(record_path))

    signal = record.p_signal

    return signal


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PTB-XL FULL DATASET PREPROCESSING")
    print("=" * 70)

    print()

    print("Project:")
    print(PROJECT_ROOT)

    print()

    print("PTB-XL:")
    print(PTBXL_DIR)

    print()

    print("Label file:")
    print(LABEL_FILE)

    # --------------------------------------------------------
    # Check paths
    # --------------------------------------------------------

    if not PTBXL_DIR.exists():
        print("ERROR: PTB-XL directory not found.")
        sys.exit(1)

    if not LABEL_FILE.exists():
        print("ERROR: Label file not found.")
        sys.exit(1)

    # --------------------------------------------------------
    # Create output directories
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SIGNAL_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Read labels
    # --------------------------------------------------------

    print()
    print("Reading labels...")

    df = pd.read_csv(LABEL_FILE)

    print(f"Total records: {len(df)}")

    required_columns = [
        "ecg_id",
        "class",
        "filename_lr"
    ]

    for column in required_columns:

        if column not in df.columns:

            print(f"ERROR: Missing column: {column}")

            sys.exit(1)

    print("[OK] Required columns found.")

    # --------------------------------------------------------
    # Class distribution
    # --------------------------------------------------------

    print()
    print("CLASS DISTRIBUTION")
    print("-" * 40)

    print(df["class"].value_counts())

    # --------------------------------------------------------
    # Output metadata
    # --------------------------------------------------------

    processed_records = []
    failed_records = []

    total_records = len(df)

    start_time = time.time()

    # --------------------------------------------------------
    # Process ECGs in chunks
    # --------------------------------------------------------

    for start in range(0, total_records, CHUNK_SIZE):

        end = min(start + CHUNK_SIZE, total_records)

        chunk = df.iloc[start:end]

        chunk_number = (start // CHUNK_SIZE) + 1

        total_chunks = (
            (total_records + CHUNK_SIZE - 1)
            // CHUNK_SIZE
        )

        print()
        print(
            f"CHUNK {chunk_number}/{total_chunks} "
            f"Records {start + 1}-{end}"
        )

        for _, row in chunk.iterrows():

            ecg_id = int(row["ecg_id"])

            record_name = str(row["filename_lr"])

            record_path = PTBXL_DIR / record_name

            try:

                # ------------------------------------------------
                # Read waveform
                # ------------------------------------------------

                signal = load_ecg(record_path)

                # ------------------------------------------------
                # Validate dimensions
                # ------------------------------------------------

                if signal.shape != (
                    EXPECTED_SAMPLES,
                    EXPECTED_LEADS
                ):

                    raise ValueError(
                        f"Unexpected shape: {signal.shape}"
                    )

                # ------------------------------------------------
                # Normalize
                # ------------------------------------------------

                signal = normalize_ecg(signal)

                # ------------------------------------------------
                # Save individual ECG
                # ------------------------------------------------

                signal_file = (
                    SIGNAL_DIR
                    / f"{ecg_id:05d}.npy"
                )

                np.save(signal_file, signal)

                # ------------------------------------------------
                # Store metadata
                # ------------------------------------------------

                processed_records.append({

                    "ecg_id": ecg_id,

                    "class": row["class"],

                    "filename_lr": record_name,

                    "signal_file": str(
                        signal_file.relative_to(PROJECT_ROOT)
                    ),

                    "samples": signal.shape[0],

                    "leads": signal.shape[1],

                    "sampling_frequency": TARGET_FS

                })

            except Exception as e:

                failed_records.append({

                    "ecg_id": ecg_id,

                    "filename_lr": record_name,

                    "error": str(e)

                })

        elapsed = time.time() - start_time

        print(
            f"Processed successfully: "
            f"{len(processed_records)}"
        )

        print(
            f"Failed: "
            f"{len(failed_records)}"
        )

        print(
            f"Elapsed time: "
            f"{elapsed / 60:.2f} minutes"
        )

    # ========================================================
    # SAVE PROCESSING METADATA
    # ========================================================

    print()
    print("=" * 70)
    print("SAVING RESULTS")
    print("=" * 70)

    processed_df = pd.DataFrame(processed_records)

    failed_df = pd.DataFrame(failed_records)

    processed_file = (
        OUTPUT_DIR
        / "ptbxl_processed_records.csv"
    )

    failed_file = (
        OUTPUT_DIR
        / "ptbxl_failed_records.csv"
    )

    processed_df.to_csv(
        processed_file,
        index=False
    )

    failed_df.to_csv(
        failed_file,
        index=False
    )

    # --------------------------------------------------------
    # Class distribution of processed records
    # --------------------------------------------------------

    if len(processed_df) > 0:

        distribution = (
            processed_df["class"]
            .value_counts()
            .reset_index()
        )

        distribution.columns = [
            "class",
            "count"
        ]

        distribution_file = (
            OUTPUT_DIR
            / "ptbxl_processed_class_distribution.csv"
        )

        distribution.to_csv(
            distribution_file,
            index=False
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = {

        "total_records": total_records,

        "successfully_processed":
            len(processed_records),

        "failed_records":
            len(failed_records),

        "expected_samples_per_record":
            EXPECTED_SAMPLES,

        "expected_leads_per_record":
            EXPECTED_LEADS,

        "sampling_frequency":
            TARGET_FS,

        "normalization":
            "global ECG z-score",

        "chunk_size":
            CHUNK_SIZE

    }

    summary_file = (
        OUTPUT_DIR
        / "ptbxl_preprocessing_summary.json"
    )

    with summary_file.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print()
    print("=" * 70)
    print("PTB-XL FULL PREPROCESSING REPORT")
    print("=" * 70)

    print()

    print(
        f"Total records: "
        f"{total_records}"
    )

    print(
        f"Successfully processed: "
        f"{len(processed_records)}"
    )

    print(
        f"Failed records: "
        f"{len(failed_records)}"
    )

    print()

    if len(failed_records) == 0:

        print(
            "[SUCCESS] All PTB-XL records "
            "processed successfully."
        )

    else:

        print(
            "[WARNING] Some records failed."
        )

        print(
            f"Check: {failed_file}"
        )

    print()

    print("Output directory:")
    print(OUTPUT_DIR)

    print()

    print("Processed metadata:")
    print(processed_file)

    print()

    print("Failed records:")
    print(failed_file)

    print()

    print("Summary:")
    print(summary_file)

    print()

    print("=" * 70)
    print("PTB-XL FULL PREPROCESSING COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()