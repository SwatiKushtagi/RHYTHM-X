import os
import glob
import numpy as np
import pandas as pd


# ============================================================
# MIT-BIH ARRHYTHMIA DATASET PREPROCESSING
# ============================================================

BASE_DIR = r"S:\ECG_Multimodel"

INPUT_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "mitbih"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "dataset_analysis",
    "mitbih",
    "preprocessed"
)

SIGNAL_DIR = os.path.join(
    OUTPUT_DIR,
    "signals"
)

os.makedirs(SIGNAL_DIR, exist_ok=True)


# ============================================================
# ECG WINDOW SETTINGS
# ============================================================

# MIT-BIH sampling frequency = 360 Hz

WINDOW_SIZE = 360

# 180 samples before annotation
BEFORE = 180

# 180 samples after annotation
AFTER = 180


# ============================================================
# MIT-BIH -> 5 CLASS MAPPING
# ============================================================

# AAMI-style grouping

CLASS_MAP = {

    # Normal
    "N": "Normal",

    # Supraventricular
    "S": "Supraventricular",
    "A": "Supraventricular",
    "a": "Supraventricular",
    "J": "Supraventricular",
    "j": "Supraventricular",
    "e": "Supraventricular",

    # Ventricular
    "V": "Ventricular",
    "E": "Ventricular",

    # Fusion
    "F": "Fusion",
    "f": "Fusion",

    # Other / unknown
    "Q": "Other",
    "/": "Other",
    "P": "Other",
    "L": "Other",
    "R": "Other",
    "B": "Other",
    "n": "Other",
    "m": "Other",
    "x": "Other",
    "p": "Other",
    "u": "Other"
}


# ============================================================
# LOAD ECG CSV
# ============================================================

def load_signal(csv_file):

    try:

        df = pd.read_csv(csv_file)

    except Exception as e:

        print(
            f"[ERROR] Could not read {csv_file}"
        )

        print(e)

        return None, None


    # --------------------------------------------------------
    # Clean column names
    # --------------------------------------------------------

    cleaned_columns = []

    for column in df.columns:

        column = str(column)

        column = column.strip()

        column = column.strip("'")

        column = column.strip('"')

        cleaned_columns.append(column)

    df.columns = cleaned_columns


    # --------------------------------------------------------
    # Select ECG lead
    # --------------------------------------------------------

    preferred_leads = [
        "MLII",
        "V1",
        "V2",
        "V4",
        "V5"
    ]

    selected_lead = None

    for lead in preferred_leads:

        if lead in df.columns:

            selected_lead = lead

            break


    if selected_lead is None:

        print(
            f"[WARNING] No supported ECG lead found: "
            f"{os.path.basename(csv_file)}"
        )

        print(
            f"Available columns: {df.columns.tolist()}"
        )

        return None, None


    # --------------------------------------------------------
    # Convert signal to numeric
    # --------------------------------------------------------

    signal = pd.to_numeric(
        df[selected_lead],
        errors="coerce"
    ).values


    # --------------------------------------------------------
    # Remove invalid values
    # --------------------------------------------------------

    valid = np.isfinite(signal)

    signal = signal[valid]


    if len(signal) < WINDOW_SIZE:

        print(
            f"[WARNING] Signal too short: "
            f"{os.path.basename(csv_file)}"
        )

        return None, None


    return signal.astype(np.float32), selected_lead


# ============================================================
# LOAD ANNOTATIONS
# ============================================================

def load_annotations(annotation_file):

    annotations = []


    try:

        with open(
            annotation_file,
            "r",
            encoding="utf-8",
            errors="ignore"
        ) as file:

            lines = file.readlines()


    except Exception as e:

        print(
            f"[ERROR] Could not read annotation file:"
        )

        print(annotation_file)

        print(e)

        return []


    for line in lines:

        line = line.strip()


        if not line:

            continue


        # Skip header
        if line.startswith("Time"):

            continue


        parts = line.split()


        if len(parts) < 3:

            continue


        try:

            sample_position = int(parts[1])

            symbol = parts[2]

        except ValueError:

            continue


        annotations.append(
            (
                sample_position,
                symbol
            )
        )


    return annotations


# ============================================================
# NORMALIZE ECG SEGMENT
# ============================================================

def normalize_segment(segment):

    segment = segment.astype(
        np.float32
    )


    mean = np.mean(segment)

    std = np.std(segment)


    if std > 1e-8:

        segment = (
            segment - mean
        ) / std

    else:

        segment = (
            segment - mean
        )


    return segment.astype(
        np.float32
    )


# ============================================================
# PROCESS ONE RECORD
# ============================================================

def process_record(
    csv_file,
    signal_counter
):

    record_name = os.path.basename(
        csv_file
    ).replace(
        ".csv",
        ""
    )


    annotation_file = os.path.join(
        INPUT_DIR,
        record_name + "annotations.txt"
    )


    # --------------------------------------------------------
    # Check annotation file
    # --------------------------------------------------------

    if not os.path.exists(
        annotation_file
    ):

        print(
            f"[WARNING] Missing annotation: "
            f"{record_name}"
        )

        return [], signal_counter


    # --------------------------------------------------------
    # Load ECG
    # --------------------------------------------------------

    signal, selected_lead = load_signal(
        csv_file
    )


    if signal is None:

        return [], signal_counter


    # --------------------------------------------------------
    # Load annotations
    # --------------------------------------------------------

    annotations = load_annotations(
        annotation_file
    )


    if len(annotations) == 0:

        print(
            f"[WARNING] No annotations: "
            f"{record_name}"
        )

        return [], signal_counter


    metadata = []


    # --------------------------------------------------------
    # Extract ECG beats
    # --------------------------------------------------------

    for sample_position, symbol in annotations:


        # Ignore unsupported annotation symbols

        if symbol not in CLASS_MAP:

            continue


        label = CLASS_MAP[symbol]


        # ----------------------------------------------------
        # Calculate window
        # ----------------------------------------------------

        start = (
            sample_position
            - BEFORE
        )

        end = (
            sample_position
            + AFTER
        )


        # ----------------------------------------------------
        # Boundary check
        # ----------------------------------------------------

        if start < 0:

            continue


        if end > len(signal):

            continue


        segment = signal[
            start:end
        ]


        if len(segment) != WINDOW_SIZE:

            continue


        # ----------------------------------------------------
        # Normalize
        # ----------------------------------------------------

        segment = normalize_segment(
            segment
        )


        # ----------------------------------------------------
        # Generate unique filename
        # ----------------------------------------------------

        signal_counter += 1


        filename = (
            f"{signal_counter:06d}.npy"
        )


        output_file = os.path.join(
            SIGNAL_DIR,
            filename
        )


        # ----------------------------------------------------
        # Save ECG signal
        # ----------------------------------------------------

        np.save(
            output_file,
            segment
        )


        # ----------------------------------------------------
        # Metadata
        # ----------------------------------------------------

        metadata.append(
            {
                "sample_id":
                    signal_counter,

                "record":
                    record_name,

                "sample_position":
                    sample_position,

                "symbol":
                    symbol,

                "class":
                    label,

                "lead":
                    selected_lead,

                "signal_file":
                    output_file,

                "length":
                    len(segment),

                "sampling_frequency":
                    360
            }
        )


    return metadata, signal_counter


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "MIT-BIH ARRHYTHMIA DATASET PREPROCESSING"
    )

    print("=" * 70)


    # --------------------------------------------------------
    # Find CSV files
    # --------------------------------------------------------

    csv_files = sorted(
        glob.glob(
            os.path.join(
                INPUT_DIR,
                "*.csv"
            )
        )
    )


    print()

    print(
        f"Input directory:\n{INPUT_DIR}"
    )

    print()

    print(
        f"CSV files found: {len(csv_files)}"
    )


    if len(csv_files) == 0:

        print()

        print(
            "[ERROR] No CSV files found."
        )

        return


    # --------------------------------------------------------
    # Process all records
    # --------------------------------------------------------

    all_metadata = []

    signal_counter = 0


    for index, csv_file in enumerate(
        csv_files,
        start=1
    ):

        record_name = os.path.basename(
            csv_file
        ).replace(
            ".csv",
            ""
        )


        print()

        print(
            f"[{index}/{len(csv_files)}] "
            f"Processing record {record_name}"
        )


        metadata, signal_counter = process_record(
            csv_file,
            signal_counter
        )


        print(
            f"    Extracted samples: "
            f"{len(metadata)}"
        )


        all_metadata.extend(
            metadata
        )


    # --------------------------------------------------------
    # Create metadata dataframe
    # --------------------------------------------------------

    metadata_df = pd.DataFrame(
        all_metadata
    )


    metadata_file = os.path.join(
        OUTPUT_DIR,
        "mitbih_processed_records.csv"
    )


    metadata_df.to_csv(
        metadata_file,
        index=False
    )


    # ========================================================
    # FINAL REPORT
    # ========================================================

    print()

    print("=" * 70)

    print(
        "PREPROCESSING COMPLETE"
    )

    print("=" * 70)


    print()

    print(
        f"Records found: "
        f"{len(csv_files)}"
    )


    print(
        f"Total ECG samples: "
        f"{len(metadata_df)}"
    )


    print(
        f"Signal directory:"
    )

    print(
        SIGNAL_DIR
    )


    print()

    print(
        "Metadata file:"
    )

    print(
        metadata_file
    )


    # --------------------------------------------------------
    # Class distribution
    # --------------------------------------------------------

    if len(metadata_df) > 0:

        print()

        print(
            "CLASS DISTRIBUTION"
        )

        print(
            "-" * 40
        )

        print(
            metadata_df[
                "class"
            ].value_counts()
        )


        # ----------------------------------------------------
        # Record distribution
        # ----------------------------------------------------

        print()

        print(
            "RECORDS PROCESSED"
        )

        print(
            "-" * 40
        )

        print(
            metadata_df[
                "record"
            ].nunique()
        )


        # ----------------------------------------------------
        # Lead distribution
        # ----------------------------------------------------

        print()

        print(
            "LEAD DISTRIBUTION"
        )

        print(
            "-" * 40
        )

        print(
            metadata_df[
                "lead"
            ].value_counts()
        )


        # ----------------------------------------------------
        # Symbol distribution
        # ----------------------------------------------------

        print()

        print(
            "ANNOTATION SYMBOL DISTRIBUTION"
        )

        print(
            "-" * 40
        )

        print(
            metadata_df[
                "symbol"
            ].value_counts()
        )


    else:

        print()

        print(
            "[ERROR] No ECG samples were generated."
        )


    print()

    print("=" * 70)

    print(
        "MIT-BIH PREPROCESSING FINISHED"
    )

    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()