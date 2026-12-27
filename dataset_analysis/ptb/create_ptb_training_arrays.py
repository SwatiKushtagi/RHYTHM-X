import os
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"dataset_analysis\ptb\preprocessed"

X_PATH = os.path.join(BASE_DIR, "X_ptb_final.npy")
Y_PATH = os.path.join(BASE_DIR, "y_ptb_final.npy")

METADATA_PATH = os.path.join(
    BASE_DIR,
    "ptb_clean_metadata.csv"
)

TRAIN_METADATA = os.path.join(
    BASE_DIR,
    "train_metadata.csv"
)

VAL_METADATA = os.path.join(
    BASE_DIR,
    "val_metadata.csv"
)

TEST_METADATA = os.path.join(
    BASE_DIR,
    "test_metadata.csv"
)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CREATING PTB TRAINING ARRAYS")
    print("=" * 70)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    X = np.load(X_PATH)
    y = np.load(Y_PATH)

    metadata = pd.read_csv(METADATA_PATH)

    train_df = pd.read_csv(TRAIN_METADATA)
    val_df = pd.read_csv(VAL_METADATA)
    test_df = pd.read_csv(TEST_METADATA)

    print("\nOriginal X:", X.shape)
    print("Original y:", y.shape)
    print("Metadata:", len(metadata))

    # --------------------------------------------------------
    # Make sure metadata order matches X/y
    # --------------------------------------------------------

    metadata["record"] = metadata["record"].astype(str)

    record_to_index = {
        record: index
        for index, record in enumerate(metadata["record"])
    }

    # --------------------------------------------------------
    # Get indexes
    # --------------------------------------------------------

    def get_indexes(df):

        records = df["record"].astype(str).tolist()

        missing = [
            record
            for record in records
            if record not in record_to_index
        ]

        if missing:

            raise ValueError(
                f"Records missing from metadata: {missing}"
            )

        return [
            record_to_index[record]
            for record in records
        ]

    train_idx = get_indexes(train_df)
    val_idx = get_indexes(val_df)
    test_idx = get_indexes(test_df)

    # --------------------------------------------------------
    # Create arrays
    # --------------------------------------------------------

    X_train = X[train_idx]
    y_train = y[train_idx]

    X_val = X[val_idx]
    y_val = y[val_idx]

    X_test = X[test_idx]
    y_test = y[test_idx]

    # --------------------------------------------------------
    # Save arrays
    # --------------------------------------------------------

    np.save(
        os.path.join(BASE_DIR, "X_train.npy"),
        X_train
    )

    np.save(
        os.path.join(BASE_DIR, "y_train.npy"),
        y_train
    )

    np.save(
        os.path.join(BASE_DIR, "X_val.npy"),
        X_val
    )

    np.save(
        os.path.join(BASE_DIR, "y_val.npy"),
        y_val
    )

    np.save(
        os.path.join(BASE_DIR, "X_test.npy"),
        X_test
    )

    np.save(
        os.path.join(BASE_DIR, "y_test.npy"),
        y_test
    )

    # --------------------------------------------------------
    # Print information
    # --------------------------------------------------------

    print("\nTRAIN")
    print("X:", X_train.shape)
    print("y:", y_train.shape)
    print(
        "Classes:",
        np.unique(
            y_train,
            return_counts=True
        )
    )

    print("\nVALIDATION")
    print("X:", X_val.shape)
    print("y:", y_val.shape)
    print(
        "Classes:",
        np.unique(
            y_val,
            return_counts=True
        )
    )

    print("\nTEST")
    print("X:", X_test.shape)
    print("y:", y_test.shape)
    print(
        "Classes:",
        np.unique(
            y_test,
            return_counts=True
        )
    )

    print("\nSaved training arrays successfully.")


if __name__ == "__main__":
    main()