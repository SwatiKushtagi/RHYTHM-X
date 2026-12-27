import pandas as pd
from pathlib import Path
import sys

# Add current directory so diagnosis_mapping can be imported
sys.path.append(str(Path(__file__).resolve().parent))

from diagnosis_mapping import get_diagnosis_name


INPUT_FILE = Path(
    r"dataset_analysis\ptb\reports\ptb_records_metadata.csv"
)

OUTPUT_DIR = Path(
    r"dataset_analysis\ptb\preprocessed"
)

OUTPUT_FILE = OUTPUT_DIR / "ptb_clean_metadata.csv"


def main():

    print("=" * 60)
    print("PTB METADATA PREPARATION")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    print(f"\nOriginal records: {len(df)}")

    # Clean column values
    df["record"] = df["record"].astype(str).str.strip()
    df["sex"] = df["sex"].astype("string").str.lower().str.strip()

    # Convert age
    df["age"] = pd.to_numeric(df["age"], errors="coerce")

    # Clean diagnosis
    df["diagnosis"] = (
        df["diagnosis"]
        .astype(str)
        .str.replace(" ", "", regex=False)
    )

    # Create primary diagnosis
    # For now use first diagnosis when multiple diagnoses exist.
    df["primary_diagnosis_code"] = (
        df["diagnosis"]
        .str.split(",")
        .str[0]
        .str.strip()
    )

    # Human-readable diagnosis
    df["primary_diagnosis"] = df[
        "primary_diagnosis_code"
    ].apply(get_diagnosis_name)

    # Encode gender
    gender_map = {
        "male": 0,
        "female": 1
    }

    df["gender_encoded"] = df["sex"].map(gender_map)

    # Missing flags
    df["age_missing"] = df["age"].isna().astype(int)
    df["gender_missing"] = df["sex"].isna().astype(int)

    # Keep records with diagnosis and signal
    df = df[
        df["mat_file"].notna()
        & df["primary_diagnosis_code"].notna()
    ].copy()

    # Sort
    df = df.sort_values("record").reset_index(drop=True)

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nSaved:")
    print(OUTPUT_FILE)

    print("\nFinal records:")
    print(len(df))

    print("\nDiagnosis distribution:")
    print(
        df["primary_diagnosis"]
        .value_counts()
        .to_string()
    )

    print("\nGender:")
    print(
        df["sex"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nAge statistics:")
    print(
        df["age"].describe()
    )

    print("\nMissing age:")
    print(df["age"].isna().sum())

    print("\nMissing gender:")
    print(df["sex"].isna().sum())

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)


if __name__ == "__main__":
    main()