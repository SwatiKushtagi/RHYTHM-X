import os
import re
import glob
import pandas as pd

# ============================================================
# PTB DIAGNOSTIC ECG DATASET INSPECTION
# ============================================================

BASE_DIR = r"datasets\ptb"
OUTPUT_DIR = r"dataset_analysis\ptb\reports"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("PTB DIAGNOSTIC ECG DATASET INSPECTION")
print("=" * 70)

print("\nDataset directory:")
print(os.path.abspath(BASE_DIR))

# ============================================================
# FIND HEADER FILES
# ============================================================

hea_files = sorted(
    glob.glob(
        os.path.join(BASE_DIR, "**", "*.hea"),
        recursive=True
    )
)

mat_files = sorted(
    glob.glob(
        os.path.join(BASE_DIR, "**", "*.mat"),
        recursive=True
    )
)

print("\nHEA files found:", len(hea_files))
print("MAT files found:", len(mat_files))

# ============================================================
# MATCH RECORDS
# ============================================================

hea_records = {
    os.path.splitext(os.path.basename(f))[0]
    for f in hea_files
}

mat_records = {
    os.path.splitext(os.path.basename(f))[0]
    for f in mat_files
}

missing_mat = sorted(hea_records - mat_records)
missing_hea = sorted(mat_records - hea_records)

print("\nMissing MAT files:", len(missing_mat))
print("Missing HEA files:", len(missing_hea))

if missing_mat:
    print("\nRecords with missing MAT:")
    print(missing_mat[:20])

if missing_hea:
    print("\nRecords with missing HEA:")
    print(missing_hea[:20])

# ============================================================
# PARSE HEADER
# ============================================================

records = []
errors = []

for i, hea_file in enumerate(hea_files, start=1):

    record_name = os.path.splitext(
        os.path.basename(hea_file)
    )[0]

    print(
        f"[{i}/{len(hea_files)}] Processing {record_name}"
    )

    try:

        with open(
            hea_file,
            "r",
            encoding="utf-8",
            errors="ignore"
        ) as f:

            lines = [
                line.strip()
                for line in f
                if line.strip()
            ]

        if not lines:
            raise ValueError("Empty header file")

        # ----------------------------------------------------
        # FIRST LINE
        # ----------------------------------------------------

        first = lines[0].split()

        record = first[0]
        leads = int(first[1])
        sampling_frequency = float(first[2])
        samples = int(first[3])

        # ----------------------------------------------------
        # DIAGNOSIS / PATIENT INFORMATION
        # ----------------------------------------------------

        age = None
        sex = None
        diagnosis = None

        for line in lines:

            if line.startswith("#Age:"):
                age = line.split(":", 1)[1].strip()

            elif line.startswith("#Sex:"):
                sex = line.split(":", 1)[1].strip()

            elif line.startswith("#Dx:"):
                diagnosis = line.split(":", 1)[1].strip()

        # ----------------------------------------------------
        # LEAD NAMES
        # ----------------------------------------------------

        lead_names = []

        for line in lines[1:]:

            if line.startswith("#"):
                continue

            parts = line.split()

            if len(parts) >= 9:
                lead_name = parts[-1]
                lead_names.append(lead_name)

        # ----------------------------------------------------
        # MAT FILE
        # ----------------------------------------------------

        mat_file = os.path.join(
            os.path.dirname(hea_file),
            record_name + ".mat"
        )

        records.append(
            {
                "record": record,
                "hea_file": os.path.abspath(hea_file),
                "mat_file": os.path.abspath(mat_file),
                "samples": samples,
                "leads": leads,
                "sampling_frequency": sampling_frequency,
                "age": age,
                "sex": sex,
                "diagnosis": diagnosis,
                "lead_names": ",".join(lead_names),
            }
        )

    except Exception as e:

        errors.append(
            {
                "record": record_name,
                "file": os.path.abspath(hea_file),
                "error": str(e),
            }
        )

# ============================================================
# DATAFRAME
# ============================================================

df = pd.DataFrame(records)

error_df = pd.DataFrame(errors)

metadata_file = os.path.join(
    OUTPUT_DIR,
    "ptb_records_metadata.csv"
)

error_file = os.path.join(
    OUTPUT_DIR,
    "ptb_inspection_errors.csv"
)

df.to_csv(
    metadata_file,
    index=False
)

error_df.to_csv(
    error_file,
    index=False
)

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PTB DATASET SUMMARY")
print("=" * 70)

print("\nRecords successfully processed:")
print(len(df))

print("\nProcessing errors:")
print(len(error_df))

if len(df) > 0:

    print("\nUnique leads:")
    print(df["leads"].value_counts())

    print("\nSampling frequencies:")
    print(df["sampling_frequency"].value_counts())

    print("\nSamples per record:")
    print(df["samples"].describe())

    print("\nSex distribution:")
    print(df["sex"].value_counts(dropna=False))

    print("\nAge distribution:")
    print(df["age"].value_counts(dropna=False).head(20))

    print("\nDiagnosis codes:")
    print(
        df["diagnosis"]
        .value_counts(dropna=False)
        .head(50)
    )

    print("\nLead names:")
    print(
        df["lead_names"]
        .value_counts()
        .head(20)
    )

# ============================================================
# CHECK COMPLETE RECORDS
# ============================================================

print("\n" + "=" * 70)
print("FILE COMPLETENESS")
print("=" * 70)

complete = 0
incomplete = 0

for _, row in df.iterrows():

    if os.path.exists(row["hea_file"]) and \
       os.path.exists(row["mat_file"]):

        complete += 1

    else:

        incomplete += 1

print("\nComplete HEA + MAT records:", complete)
print("Incomplete records:", incomplete)

# ============================================================
# FIRST RECORD
# ============================================================

if len(df) > 0:

    print("\n" + "=" * 70)
    print("FIRST RECORD")
    print("=" * 70)

    first_record = df.iloc[0]

    for column in df.columns:

        print(
            f"{column}: {first_record[column]}"
        )

# ============================================================
# SAVE DIAGNOSIS DISTRIBUTION
# ============================================================

diagnosis_distribution = (
    df["diagnosis"]
    .value_counts(dropna=False)
    .reset_index()
)

diagnosis_distribution.columns = [
    "diagnosis",
    "count"
]

diagnosis_distribution.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "ptb_diagnosis_distribution.csv"
    ),
    index=False
)

# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("PTB INSPECTION COMPLETED")
print("=" * 70)

print("\nMetadata:")
print(metadata_file)

print("\nDiagnosis report:")
print(
    os.path.join(
        OUTPUT_DIR,
        "ptb_diagnosis_distribution.csv"
    )
)

print("\nErrors:")
print(error_file)

print("\nNext step:")
print(
    "Review the diagnosis distribution before preprocessing."
)