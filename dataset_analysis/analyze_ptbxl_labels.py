from pathlib import Path
import ast
import pandas as pd
from collections import Counter


PTBXL_DIR = Path(r"S:\ptb-xl")

DATABASE_FILE = PTBXL_DIR / "ptbxl_database.csv"

OUTPUT_DIR = Path(__file__).resolve().parent


def parse_scp_codes(value):
    """
    Convert the SCP codes string into a Python dictionary.
    """

    try:
        return ast.literal_eval(value)
    except Exception:
        return {}


def main():

    print("=" * 70)
    print("PTB-XL LABEL ANALYSIS")
    print("=" * 70)

    print()
    print("Database:")
    print(DATABASE_FILE)

    if not DATABASE_FILE.exists():

        print()
        print("ERROR: ptbxl_database.csv not found.")

        return

    df = pd.read_csv(DATABASE_FILE)

    print()
    print(f"Total records: {len(df):,}")

    # --------------------------------------------------------
    # Parse SCP codes
    # --------------------------------------------------------

    print()
    print("-" * 70)
    print("PARSING SCP CODES")
    print("-" * 70)

    all_codes = Counter()

    record_code_rows = []

    for _, row in df.iterrows():

        codes = parse_scp_codes(
            row["scp_codes"]
        )

        for code, probability in codes.items():

            all_codes[code] += 1

            record_code_rows.append({
                "ecg_id": row["ecg_id"],
                "patient_id": row["patient_id"],
                "code": code,
                "probability": probability
            })

    print()
    print(
        f"Unique SCP diagnostic codes: "
        f"{len(all_codes)}"
    )

    print()
    print("Most common SCP codes:")

    for code, count in all_codes.most_common(30):

        print(
            f"{code:15s} {count:6d}"
        )

    # --------------------------------------------------------
    # Save SCP distribution
    # --------------------------------------------------------

    distribution_file = (
        OUTPUT_DIR /
        "ptbxl_scp_code_distribution.csv"
    )

    distribution_df = pd.DataFrame(
        [
            {
                "code": code,
                "record_count": count
            }
            for code, count in all_codes.most_common()
        ]
    )

    distribution_df.to_csv(
        distribution_file,
        index=False
    )

    # --------------------------------------------------------
    # Save individual record labels
    # --------------------------------------------------------

    record_labels_file = (
        OUTPUT_DIR /
        "ptbxl_record_labels.csv"
    )

    pd.DataFrame(
        record_code_rows
    ).to_csv(
        record_labels_file,
        index=False
    )

    # --------------------------------------------------------
    # MI information
    # --------------------------------------------------------

    print()
    print("-" * 70)
    print("MYOCARDIAL INFARCTION INFORMATION")
    print("-" * 70)

    if "infarction_stadium1" in df.columns:

        stadium1 = (
            df["infarction_stadium1"]
            .dropna()
        )

        print()
        print(
            "infarction_stadium1 records:",
            len(stadium1)
        )

        print()
        print(
            "Stadium 1 values:"
        )

        print(
            stadium1.value_counts()
            .to_string()
        )

    if "infarction_stadium2" in df.columns:

        stadium2 = (
            df["infarction_stadium2"]
            .dropna()
        )

        print()
        print(
            "infarction_stadium2 records:",
            len(stadium2)
        )

        print()
        print(
            "Stadium 2 values:"
        )

        print(
            stadium2.value_counts()
            .to_string()
        )

    # --------------------------------------------------------
    # Diagnostic report availability
    # --------------------------------------------------------

    if "report" in df.columns:

        reports = (
            df["report"]
            .fillna("")
            .astype(str)
        )

        non_empty_reports = (
            reports.str.strip() != ""
        ).sum()

        print()
        print(
            f"Non-empty reports: "
            f"{non_empty_reports:,}"
        )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("LABEL ANALYSIS COMPLETED")
    print("=" * 70)

    print()
    print("Created:")

    print(
        distribution_file
    )

    print(
        record_labels_file
    )


if __name__ == "__main__":
    main()