import os
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"dataset_analysis\ptb\preprocessed"

X_PATH = os.path.join(BASE_DIR, "X_ptb.npy")
Y_PATH = os.path.join(BASE_DIR, "y_ptb.npy")

METADATA_PATH = os.path.join(
    BASE_DIR,
    "ptb_clean_metadata.csv"
)

TRAIN_PATH = os.path.join(
    BASE_DIR,
    "train_metadata.csv"
)

VAL_PATH = os.path.join(
    BASE_DIR,
    "val_metadata.csv"
)

TEST_PATH = os.path.join(
    BASE_DIR,
    "test_metadata.csv"
)


# ============================================================
# CLASS MAPPING
# ============================================================

CLASS_MAPPING = {
    0: 0,   # Sinus Rhythm
    1: 1,   # Myocardial Infarction
    2: 2,   # Coronary Artery Disease
    4: 3    # Other Cardiac Abnormality
}


CLASS_NAMES = {
    0: "Sinus Rhythm",
    1: "Myocardial Infarction",
    2: "Coronary Artery Disease",
    3: "Other Cardiac Abnormality"
}


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PTB ARRAY PREPARATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Load arrays
    # --------------------------------------------------------

    X = np.load(X_PATH)
    y = np.load(Y_PATH)

    print("\nOriginal X shape:", X.shape)
    print("Original y shape:", y.shape)

    # --------------------------------------------------------
    # Remap labels
    # --------------------------------------------------------

    y_new = np.array(
        [CLASS_MAPPING[int(label)] for label in y],
        dtype=np.int64
    )

    print("\nOriginal labels:")
    print(np.unique(y, return_counts=True))

    print("\nNew labels:")
    print(np.unique(y_new, return_counts=True))

    # --------------------------------------------------------
    # Save remapped arrays
    # --------------------------------------------------------

    np.save(
        os.path.join(BASE_DIR, "X_ptb_final.npy"),
        X
    )

    np.save(
        os.path.join(BASE_DIR, "y_ptb_final.npy"),
        y_new
    )

    # --------------------------------------------------------
    # Print class information
    # --------------------------------------------------------

    print("\nClass mapping:")

    for old, new in CLASS_MAPPING.items():

        print(
            f"{old} -> {new} -> {CLASS_NAMES[new]}"
        )

    # --------------------------------------------------------
    # Verify data
    # --------------------------------------------------------

    print("\nData verification:")

    print("Shape:", X.shape)

    print("NaN:", np.isnan(X).sum())

    print("Inf:", np.isinf(X).sum())

    print(
        "Minimum:",
        np.min(X)
    )

    print(
        "Maximum:",
        np.max(X)
    )

    print(
        "Mean:",
        np.mean(X)
    )

    print(
        "Std:",
        np.std(X)
    )

    print("\nSaved:")

    print(
        os.path.join(
            BASE_DIR,
            "X_ptb_final.npy"
        )
    )

    print(
        os.path.join(
            BASE_DIR,
            "y_ptb_final.npy"
        )
    )


if __name__ == "__main__":
    main()