from pathlib import Path
import csv
import re

import numpy as np
import pandas as pd


# ============================================================
# MIT-BIH BEAT PREPROCESSING V1
# ============================================================

print("=" * 75)
print("MIT-BIH BEAT PREPROCESSING V1")
print("=" * 75)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "datasets" / "mitbih"

OUTPUT_DIR = BASE_DIR / "datasets" / "mitbih_processed"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


print()
print("Dataset directory:")
print(DATA_DIR)

print()
print("Output directory:")
print(OUTPUT_DIR)


# ============================================================
# CONFIGURATION
# ============================================================

SAMPLING_RATE = 360

# 300 samples ≈ 0.833 seconds
WINDOW_SIZE = 300

# Number of samples before annotation
LEFT_SAMPLES = 150

# Number of samples after annotation
RIGHT_SAMPLES = 150


# ============================================================
# RECORD CONFIGURATION
# ============================================================

# Standard paced-record exclusions
EXCLUDED_RECORDS = {
    "102",
    "104",
    "107",
    "217",
}


# ============================================================
# AAMI FIVE-CLASS MAPPING
# ============================================================

CLASS_MAPPING = {
    "N": 0,
    "L": 0,
    "R": 0,
    "e": 0,
    "j": 0,

    "A": 1,
    "a": 1,
    "J": 1,
    "S": 1,

    "V": 2,
    "E": 2,

    "F": 3,

    "/": 4,
    "f": 4,
    "Q": 4,
}


CLASS_NAMES = {
    0: "N",
    1: "S",
    2: "V",
    3: "F",
    4: "Q",
}


CLASS_MEANINGS = {
    0: "Normal",
    1: "Supraventricular ectopic",
    2: "Ventricular ectopic",
    3: "Fusion",
    4: "Unknown/Paced",
}


# ============================================================
# STANDARD INTER-PATIENT RECORD SPLIT
# ============================================================

DS1_RECORDS = [
    "101",
    "106",
    "108",
    "109",
    "112",
    "114",
    "115",
    "116",
    "118",
    "119",
    "122",
    "124",
    "201",
    "203",
    "205",
    "207",
    "208",
    "209",
    "215",
    "220",
    "223",
    "230",
]


DS2_RECORDS = [
    "100",
    "103",
    "105",
    "111",
    "113",
    "117",
    "121",
    "123",
    "200",
    "202",
    "210",
    "212",
    "213",
    "214",
    "219",
    "221",
    "222",
    "228",
    "231",
    "232",
    "233",
    "234",
]


# ============================================================
# VALIDATION RECORDS
# ============================================================

# Deterministic record-level validation split.
#
# These records are taken only from DS1.
#
# The remaining DS1 records are training records.
#
# DS2 remains completely untouched until final testing.

VAL_RECORDS = {
    "112",
    "118",
    "201",
    "208",
    "220",
}


TRAIN_RECORDS = [
    record
    for record in DS1_RECORDS
    if record not in VAL_RECORDS
]


TEST_RECORDS = DS2_RECORDS


# ============================================================
# SANITY CHECK RECORD SPLITS
# ============================================================

assert set(TRAIN_RECORDS).isdisjoint(
    set(VAL_RECORDS)
)

assert set(TRAIN_RECORDS).isdisjoint(
    set(TEST_RECORDS)
)

assert set(VAL_RECORDS).isdisjoint(
    set(TEST_RECORDS)
)

assert len(TRAIN_RECORDS) + len(VAL_RECORDS) == len(DS1_RECORDS)

assert len(TEST_RECORDS) == len(DS2_RECORDS)


print()
print("=" * 75)
print("RECORD SPLIT")
print("=" * 75)

print()
print(f"Training records:   {len(TRAIN_RECORDS)}")
print(f"Validation records: {len(VAL_RECORDS)}")
print(f"Test records:       {len(TEST_RECORDS)}")

print()
print("Training:")
print(", ".join(TRAIN_RECORDS))

print()
print("Validation:")
print(", ".join(sorted(VAL_RECORDS)))

print()
print("Test:")
print(", ".join(TEST_RECORDS))


# ============================================================
# CSV COLUMN CLEANING
# ============================================================

def clean_column_name(name):
    """
    Convert:

        'sample #'
        'MLII'
        'V5'

    into:

        sample #
        MLII
        V5
    """

    name = str(name).strip()

    name = name.strip("'")
    name = name.strip('"')

    name = name.strip()

    return name


# ============================================================
# LOAD SIGNAL
# ============================================================

def load_mlii_signal(record_id):
    """
    Load the MLII signal for one MIT-BIH record.
    """

    csv_path = DATA_DIR / f"{record_id}.csv"

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Signal file not found: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    df.columns = [
        clean_column_name(column)
        for column in df.columns
    ]

    required_columns = {
        "sample #",
        "MLII",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Record {record_id}: "
            f"missing columns {sorted(missing)}. "
            f"Found columns: {list(df.columns)}"
        )

    sample_numbers = df["sample #"].to_numpy(
        dtype=np.int64
    )

    signal = df["MLII"].to_numpy(
        dtype=np.float32
    )

    # --------------------------------------------------------
    # Signal sanity checks
    # --------------------------------------------------------

    if len(signal) != 650000:
        raise ValueError(
            f"Record {record_id}: expected "
            f"650000 samples, got {len(signal)}"
        )

    expected_samples = np.arange(
        len(sample_numbers),
        dtype=np.int64
    )

    if not np.array_equal(
        sample_numbers,
        expected_samples
    ):
        raise ValueError(
            f"Record {record_id}: "
            f"sample numbers are not continuous."
        )

    if not np.all(
        np.isfinite(signal)
    ):
        raise ValueError(
            f"Record {record_id}: "
            f"signal contains NaN or infinity."
        )

    return signal


# ============================================================
# LOAD ANNOTATIONS
# ============================================================

def load_annotations(record_id):
    """
    Read the exported MIT-BIH annotation text file.

    Expected structure:

        Time Sample # Type Sub Chan Num Aux
    """

    annotation_path = (
        DATA_DIR /
        f"{record_id}annotations.txt"
    )

    if not annotation_path.exists():
        raise FileNotFoundError(
            f"Annotation file not found: "
            f"{annotation_path}"
        )

    annotations = []

    with open(
        annotation_path,
        "r",
        encoding="utf-8",
        errors="replace"
    ) as f:

        lines = f.readlines()

    # --------------------------------------------------------
    # Skip header
    # --------------------------------------------------------

    for line in lines:

        line = line.strip()

        if not line:
            continue

        if line.lower().startswith("time"):
            continue

        parts = line.split()

        # Minimum:
        # Time Sample Type
        if len(parts) < 3:
            continue

        time_value = parts[0]

        sample_text = parts[1]

        symbol = parts[2]

        # ----------------------------------------------------
        # Validate sample number
        # ----------------------------------------------------

        try:
            sample_index = int(sample_text)
        except ValueError:
            continue

        # ----------------------------------------------------
        # We only want AAMI beat classes.
        # Non-beat annotations such as:
        #
        # +
        # ~
        # !
        # "
        # x
        # |
        # #
        # [
        # ]
        #
        # are ignored here.
        # ----------------------------------------------------

        if symbol not in CLASS_MAPPING:
            continue

        class_id = CLASS_MAPPING[symbol]

        annotations.append(
            {
                "sample": sample_index,
                "symbol": symbol,
                "class_id": class_id,
                "time": time_value,
            }
        )

    return annotations


# ============================================================
# NORMALIZE BEAT
# ============================================================

def normalize_beat(beat):
    """
    Per-beat z-score normalization.

    This removes baseline/amplitude scale differences
    while preserving the waveform morphology.
    """

    beat = beat.astype(
        np.float32,
        copy=False
    )

    mean = np.mean(beat)

    std = np.std(beat)

    if std < 1e-6:
        return np.zeros_like(
            beat,
            dtype=np.float32
        )

    beat = (
        beat - mean
    ) / std

    return beat.astype(
        np.float32
    )


# ============================================================
# PROCESS ONE RECORD
# ============================================================

def process_record(record_id):

    print(
        f"Processing record {record_id}..."
    )

    signal = load_mlii_signal(
        record_id
    )

    annotations = load_annotations(
        record_id
    )

    X = []

    y = []

    symbols = []

    sample_indices = []

    skipped_boundary = 0

    skipped_invalid = 0

    for annotation in annotations:

        sample = annotation["sample"]

        class_id = annotation["class_id"]

        symbol = annotation["symbol"]

        start = sample - LEFT_SAMPLES

        end = sample + RIGHT_SAMPLES

        # ----------------------------------------------------
        # Boundary check
        # ----------------------------------------------------

        if start < 0 or end > len(signal):
            skipped_boundary += 1
            continue

        beat = signal[start:end]

        # ----------------------------------------------------
        # Length check
        # ----------------------------------------------------

        if len(beat) != WINDOW_SIZE:
            skipped_invalid += 1
            continue

        # ----------------------------------------------------
        # Normalize
        # ----------------------------------------------------

        beat = normalize_beat(
            beat
        )

        X.append(beat)

        y.append(class_id)

        symbols.append(symbol)

        sample_indices.append(sample)

    if len(X) == 0:

        raise RuntimeError(
            f"Record {record_id}: "
            f"no usable beats found."
        )

    X = np.asarray(
        X,
        dtype=np.float32
    )

    y = np.asarray(
        y,
        dtype=np.int64
    )

    sample_indices = np.asarray(
        sample_indices,
        dtype=np.int64
    )

    record_ids = np.asarray(
        [record_id] * len(y)
    )

    return (
        X,
        y,
        record_ids,
        sample_indices,
        symbols,
        skipped_boundary,
        skipped_invalid
    )


# ============================================================
# PROCESS RECORD GROUP
# ============================================================

def process_group(
    record_list,
    group_name
):

    print()
    print("=" * 75)
    print(f"PROCESSING {group_name.upper()}")
    print("=" * 75)

    all_X = []

    all_y = []

    all_records = []

    all_samples = []

    all_symbols = []

    total_boundary = 0

    total_invalid = 0

    for index, record_id in enumerate(
        record_list,
        start=1
    ):

        print(
            f"[{index}/{len(record_list)}] "
            f"Record {record_id}"
        )

        (
            X,
            y,
            records,
            samples,
            symbols,
            skipped_boundary,
            skipped_invalid
        ) = process_record(
            record_id
        )

        all_X.append(X)

        all_y.append(y)

        all_records.append(records)

        all_samples.append(samples)

        all_symbols.extend(symbols)

        total_boundary += skipped_boundary

        total_invalid += skipped_invalid

        print(
            f"    usable beats: {len(y):,}"
        )

        if skipped_boundary > 0:
            print(
                f"    boundary skipped: "
                f"{skipped_boundary}"
            )

        if skipped_invalid > 0:
            print(
                f"    invalid skipped: "
                f"{skipped_invalid}"
            )

    # --------------------------------------------------------
    # Combine records
    # --------------------------------------------------------

    X = np.concatenate(
        all_X,
        axis=0
    )

    y = np.concatenate(
        all_y,
        axis=0
    )

    records = np.concatenate(
        all_records,
        axis=0
    )

    samples = np.concatenate(
        all_samples,
        axis=0
    )

    print()
    print(
        f"{group_name} total beats: "
        f"{len(y):,}"
    )

    print(
        f"{group_name} X shape: "
        f"{X.shape}"
    )

    print(
        f"{group_name} y shape: "
        f"{y.shape}"
    )

    print()
    print(
        "Class distribution:"
    )

    unique, counts = np.unique(
        y,
        return_counts=True
    )

    for class_id in range(5):

        count = int(
            counts[
                np.where(
                    unique == class_id
                )[0][0]
            ]
        ) if class_id in unique else 0

        print(
            f"{class_id} - "
            f"{CLASS_NAMES[class_id]}: "
            f"{count:,}"
        )

    return (
        X,
        y,
        records,
        samples,
        all_symbols,
        total_boundary,
        total_invalid
    )


# ============================================================
# SAVE DATASET
# ============================================================

def save_group(
    group_name,
    X,
    y,
    records,
    samples
):

    np.save(
        OUTPUT_DIR / f"X_{group_name}.npy",
        X
    )

    np.save(
        OUTPUT_DIR / f"y_{group_name}.npy",
        y
    )

    np.save(
        OUTPUT_DIR / f"record_{group_name}.npy",
        records
    )

    np.save(
        OUTPUT_DIR / f"sample_{group_name}.npy",
        samples
    )

    print()
    print(
        f"Saved {group_name} files."
    )


# ============================================================
# PROCESS TRAIN
# ============================================================

(
    X_train,
    y_train,
    record_train,
    sample_train,
    symbols_train,
    boundary_train,
    invalid_train
) = process_group(
    TRAIN_RECORDS,
    "train"
)

save_group(
    "train",
    X_train,
    y_train,
    record_train,
    sample_train
)


# ============================================================
# PROCESS VALIDATION
# ============================================================

(
    X_val,
    y_val,
    record_val,
    sample_val,
    symbols_val,
    boundary_val,
    invalid_val
) = process_group(
    sorted(VAL_RECORDS),
    "val"
)

save_group(
    "val",
    X_val,
    y_val,
    record_val,
    sample_val
)


# ============================================================
# PROCESS TEST
# ============================================================

(
    X_test,
    y_test,
    record_test,
    sample_test,
    symbols_test,
    boundary_test,
    invalid_test
) = process_group(
    TEST_RECORDS,
    "test"
)

save_group(
    "test",
    X_test,
    y_test,
    record_test,
    sample_test
)


# ============================================================
# SAVE CLASS MAPPING
# ============================================================

mapping_path = (
    OUTPUT_DIR /
    "class_mapping.csv"
)

with open(
    mapping_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow(
        [
            "class_id",
            "class_name",
            "meaning",
            "symbols"
        ]
    )

    grouped_symbols = {
        0: "N,L,R,e,j",
        1: "A,a,J,S",
        2: "V,E",
        3: "F",
        4: "/,f,Q",
    }

    for class_id in range(5):

        writer.writerow(
            [
                class_id,
                CLASS_NAMES[class_id],
                CLASS_MEANINGS[class_id],
                grouped_symbols[class_id],
            ]
        )


# ============================================================
# SAVE RECORD SPLIT
# ============================================================

split_path = (
    OUTPUT_DIR /
    "record_split.csv"
)

with open(
    split_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow(
        [
            "record_id",
            "split"
        ]
    )

    for record_id in TRAIN_RECORDS:

        writer.writerow(
            [
                record_id,
                "train"
            ]
        )

    for record_id in sorted(
        VAL_RECORDS
    ):

        writer.writerow(
            [
                record_id,
                "val"
            ]
        )

    for record_id in TEST_RECORDS:

        writer.writerow(
            [
                record_id,
                "test"
            ]
        )


# ============================================================
# SAVE PREPROCESSING SUMMARY
# ============================================================

summary_path = (
    OUTPUT_DIR /
    "preprocessing_summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "MIT-BIH PREPROCESSING SUMMARY\n"
    )

    f.write(
        "=" * 60 + "\n\n"
    )

    f.write(
        f"Sampling rate: {SAMPLING_RATE} Hz\n"
    )

    f.write(
        f"Window size: {WINDOW_SIZE} samples\n"
    )

    f.write(
        f"Left samples: {LEFT_SAMPLES}\n"
    )

    f.write(
        f"Right samples: {RIGHT_SAMPLES}\n"
    )

    f.write(
        "Lead: MLII\n"
    )

    f.write(
        "Normalization: per-beat z-score\n\n"
    )

    f.write(
        "Excluded records:\n"
    )

    for record_id in sorted(
        EXCLUDED_RECORDS
    ):

        f.write(
            f"{record_id}\n"
        )

    f.write(
        "\nTraining records:\n"
    )

    for record_id in TRAIN_RECORDS:

        f.write(
            f"{record_id}\n"
        )

    f.write(
        "\nValidation records:\n"
    )

    for record_id in sorted(
        VAL_RECORDS
    ):

        f.write(
            f"{record_id}\n"
        )

    f.write(
        "\nTest records:\n"
    )

    for record_id in TEST_RECORDS:

        f.write(
            f"{record_id}\n"
        )

    f.write(
        "\nDataset shapes:\n"
    )

    f.write(
        f"Train: {X_train.shape}\n"
    )

    f.write(
        f"Val:   {X_val.shape}\n"
    )

    f.write(
        f"Test:  {X_test.shape}\n"
    )

    f.write(
        "\nSkipped boundary beats:\n"
    )

    f.write(
        f"Train: {boundary_train}\n"
    )

    f.write(
        f"Val:   {boundary_val}\n"
    )

    f.write(
        f"Test:  {boundary_test}\n"
    )

    f.write(
        "\nSkipped invalid beats:\n"
    )

    f.write(
        f"Train: {invalid_train}\n"
    )

    f.write(
        f"Val:   {invalid_val}\n"
    )

    f.write(
        f"Test:  {invalid_test}\n"
    )


# ============================================================
# FINAL VERIFICATION
# ============================================================

print()
print("=" * 75)
print("FINAL DATASET VERIFICATION")
print("=" * 75)

print()

print(
    f"Train X: {X_train.shape}"
)

print(
    f"Train y: {y_train.shape}"
)

print(
    f"Val X:   {X_val.shape}"
)

print(
    f"Val y:   {y_val.shape}"
)

print(
    f"Test X:  {X_test.shape}"
)

print(
    f"Test y:  {y_test.shape}"
)


# ------------------------------------------------------------
# Shape checks
# ------------------------------------------------------------

assert X_train.ndim == 2
assert X_val.ndim == 2
assert X_test.ndim == 2

assert X_train.shape[1] == WINDOW_SIZE
assert X_val.shape[1] == WINDOW_SIZE
assert X_test.shape[1] == WINDOW_SIZE

assert len(X_train) == len(y_train)
assert len(X_val) == len(y_val)
assert len(X_test) == len(y_test)


# ------------------------------------------------------------
# Label checks
# ------------------------------------------------------------

assert set(
    np.unique(y_train)
).issubset(set(range(5)))

assert set(
    np.unique(y_val)
).issubset(set(range(5)))

assert set(
    np.unique(y_test)
).issubset(set(range(5)))


# ------------------------------------------------------------
# Record leakage checks
# ------------------------------------------------------------

train_records = set(
    record_train.tolist()
)

val_records = set(
    record_val.tolist()
)

test_records = set(
    record_test.tolist()
)

assert train_records.isdisjoint(
    val_records
)

assert train_records.isdisjoint(
    test_records
)

assert val_records.isdisjoint(
    test_records
)


# ------------------------------------------------------------
# Numerical checks
# ------------------------------------------------------------

assert np.all(
    np.isfinite(X_train)
)

assert np.all(
    np.isfinite(X_val)
)

assert np.all(
    np.isfinite(X_test)
)


print()
print("Shape checks: PASS")
print("Label checks: PASS")
print("Record leakage checks: PASS")
print("Numerical checks: PASS")


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 75)
print("MIT-BIH PREPROCESSING COMPLETE")
print("=" * 75)

print()
print("Output directory:")
print(OUTPUT_DIR)

print()
print("Files created:")

for file in sorted(
    OUTPUT_DIR.iterdir()
):

    print(
        f"  {file.name}"
    )

print()
print("Ready for MIT-BIH model training.")