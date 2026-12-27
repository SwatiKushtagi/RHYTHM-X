import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# CONFIG
# ============================================================

METADATA_PATH = r"dataset_analysis\ptb\preprocessed\ptb_clean_metadata.csv"

OUTPUT_DIR = r"dataset_analysis\ptb\preprocessed"

RANDOM_STATE = 42


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CREATING PTB TRAIN VALIDATION TEST SPLIT")
    print("=" * 70)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(METADATA_PATH)

    print("\nTotal records:", len(df))

    # --------------------------------------------------------
    # First split
    # 70% train
    # 30% temporary
    # --------------------------------------------------------

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=df["class_id"]
    )

    # --------------------------------------------------------
    # Second split
    # 15% validation
    # 15% test
    # --------------------------------------------------------

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp_df["class_id"]
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    train_path = os.path.join(
        OUTPUT_DIR,
        "train_metadata.csv"
    )

    val_path = os.path.join(
        OUTPUT_DIR,
        "val_metadata.csv"
    )

    test_path = os.path.join(
        OUTPUT_DIR,
        "test_metadata.csv"
    )

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    # --------------------------------------------------------
    # Print information
    # --------------------------------------------------------

    print("\nTrain:", len(train_df))
    print("Validation:", len(val_df))
    print("Test:", len(test_df))

    print("\nTRAIN DISTRIBUTION")
    print(train_df["class_name"].value_counts())

    print("\nVALIDATION DISTRIBUTION")
    print(val_df["class_name"].value_counts())

    print("\nTEST DISTRIBUTION")
    print(test_df["class_name"].value_counts())

    print("\nSaved:")

    print(train_path)
    print(val_path)
    print(test_path)


if __name__ == "__main__":
    main()