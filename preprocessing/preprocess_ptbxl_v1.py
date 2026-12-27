import os
import numpy as np
import pandas as pd
import wfdb

# ============================================================
# PTB-XL SIGNAL PREPROCESSING V1
# ============================================================

DATASET_DIR = r"S:\ptb-xl"
PROJECT_DIR = r"S:\ECG_Multimodel"

INPUT_CSV = os.path.join(
    PROJECT_DIR,
    "dataset_analysis",
    "ptbxl_clean_singleclass.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "datasets",
    "ptbxl_processed"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

TARGET_LENGTH = 5000
NUM_LEADS = 12

CLASS_MAP = {
    "NORM": 0,
    "MI": 1,
    "HYP": 2,
    "CD": 3,
    "STTC": 4
}

# ------------------------------------------------------------
# Load metadata
# ------------------------------------------------------------

print("=" * 75)
print("PTB-XL SIGNAL PREPROCESSING V1")
print("=" * 75)

print("\nLoading clean metadata...")

df = pd.read_csv(INPUT_CSV)

print(f"Total clean records: {len(df)}")

df["label"] = df["diagnostic_class"].map(CLASS_MAP)

print("\nClass distribution:")
print(df["diagnostic_class"].value_counts())

# ------------------------------------------------------------
# Verify labels
# ------------------------------------------------------------

if df["label"].isna().any():
    print("\nERROR: Unknown labels detected.")
    print(df[df["label"].isna()]["diagnostic_class"].unique())
    raise ValueError("Unknown diagnostic class found.")

df["label"] = df["label"].astype(int)

# ------------------------------------------------------------
# Official PTB-XL split
# ------------------------------------------------------------

train_df = df[df["strat_fold"].between(1, 8)].copy()
val_df = df[df["strat_fold"] == 9].copy()
test_df = df[df["strat_fold"] == 10].copy()

print("\n" + "=" * 75)
print("DATASET SPLIT")
print("=" * 75)

print(f"\nTraining:   {len(train_df)}")
print(f"Validation: {len(val_df)}")
print(f"Test:       {len(test_df)}")

print("\nTraining distribution:")
print(train_df["diagnostic_class"].value_counts())

print("\nValidation distribution:")
print(val_df["diagnostic_class"].value_counts())

print("\nTest distribution:")
print(test_df["diagnostic_class"].value_counts())

# ------------------------------------------------------------
# Signal loading
# ------------------------------------------------------------

def load_ecg(row):

    filename = str(row["filename_hr"])

    # filename_hr is normally something like:
    # records500/00000/00001_hr

    record_path = os.path.join(
        DATASET_DIR,
        filename
    )

    # Remove extension if present
    record_path = os.path.splitext(record_path)[0]

    signal, fields = wfdb.rdsamp(record_path)

    signal = np.asarray(
        signal,
        dtype=np.float32
    )

    return signal


# ------------------------------------------------------------
# Signal normalization
# ------------------------------------------------------------

def normalize_signal(signal):

    # Per-lead z-score normalization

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

    std[std < 1e-6] = 1.0

    signal = (
        signal - mean
    ) / std

    return signal


# ------------------------------------------------------------
# Fixed length
# ------------------------------------------------------------

def fix_length(signal):

    current_length = signal.shape[0]

    if current_length == TARGET_LENGTH:
        return signal

    if current_length > TARGET_LENGTH:

        start = (
            current_length - TARGET_LENGTH
        ) // 2

        end = (
            start + TARGET_LENGTH
        )

        return signal[start:end]

    # Padding

    output = np.zeros(
        (
            TARGET_LENGTH,
            NUM_LEADS
        ),
        dtype=np.float32
    )

    output[:current_length] = signal

    return output


# ------------------------------------------------------------
# Process dataframe
# ------------------------------------------------------------

def process_dataset(input_df, name):

    print("\n" + "=" * 75)
    print(f"PROCESSING {name.upper()}")
    print("=" * 75)

    X = []
    y = []
    ids = []

    total = len(input_df)

    for counter, (_, row) in enumerate(
        input_df.iterrows(),
        start=1
    ):

        try:

            signal = load_ecg(row)

            # Check leads
            if signal.ndim != 2:
                raise ValueError(
                    f"Unexpected signal shape: {signal.shape}"
                )

            if signal.shape[1] != NUM_LEADS:
                raise ValueError(
                    f"Expected {NUM_LEADS} leads, "
                    f"found {signal.shape[1]}"
                )

            signal = normalize_signal(signal)

            signal = fix_length(signal)

            X.append(signal)
            y.append(int(row["label"]))
            ids.append(int(row["ecg_id"]))

        except Exception as e:

            print(
                f"\nERROR ECG {row['ecg_id']}: {e}"
            )

        if counter % 500 == 0 or counter == total:
            print(
                f"Processed {counter}/{total}"
            )

    X = np.asarray(
        X,
        dtype=np.float32
    )

    y = np.asarray(
        y,
        dtype=np.int64
    )

    ids = np.asarray(
        ids,
        dtype=np.int64
    )

    print("\nFinished:", name)

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    print("\nLabel distribution:")

    unique, counts = np.unique(
        y,
        return_counts=True
    )

    for label, count in zip(
        unique,
        counts
    ):

        class_name = [
            k for k, v in CLASS_MAP.items()
            if v == label
        ][0]

        print(
            f"{label} - {class_name}: {count}"
        )

    # Save

    np.save(
        os.path.join(
            OUTPUT_DIR,
            f"X_{name}.npy"
        ),
        X
    )

    np.save(
        os.path.join(
            OUTPUT_DIR,
            f"y_{name}.npy"
        ),
        y
    )

    np.save(
        os.path.join(
            OUTPUT_DIR,
            f"ids_{name}.npy"
        ),
        ids
    )

    print(
        f"\nSaved {name} files."
    )

    return X, y, ids


# ------------------------------------------------------------
# Process all splits
# ------------------------------------------------------------

X_train, y_train, ids_train = process_dataset(
    train_df,
    "train"
)

X_val, y_val, ids_val = process_dataset(
    val_df,
    "val"
)

X_test, y_test, ids_test = process_dataset(
    test_df,
    "test"
)

# ------------------------------------------------------------
# Save class mapping
# ------------------------------------------------------------

mapping_df = pd.DataFrame(
    [
        {
            "class_name": name,
            "class_id": idx
        }
        for name, idx in CLASS_MAP.items()
    ]
)

mapping_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "class_mapping.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# Final summary
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("PTB-XL PREPROCESSING COMPLETE")
print("=" * 75)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nFiles created:")

print("X_train.npy")
print("y_train.npy")
print("ids_train.npy")

print("X_val.npy")
print("y_val.npy")
print("ids_val.npy")

print("X_test.npy")
print("y_test.npy")
print("ids_test.npy")

print("class_mapping.csv")

print("\nExpected signal shape:")
print(
    "(samples, 5000, 12)"
)

print("\nClass mapping:")
print("0 = NORM")
print("1 = MI")
print("2 = HYP")
print("3 = CD")
print("4 = STTC")

print("\nDone.")