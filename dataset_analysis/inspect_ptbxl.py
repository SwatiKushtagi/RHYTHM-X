import os
import ast
import pandas as pd
from collections import Counter

# ============================================================
# PTB-XL DATASET INSPECTION
# ============================================================

DATASET_PATH = r"S:\ptb-xl"

DATABASE_FILE = os.path.join(DATASET_PATH, "ptbxl_database.csv")
SCP_FILE = os.path.join(DATASET_PATH, "scp_statements.csv")

print("=" * 75)
print("PTB-XL DATASET INSPECTION")
print("=" * 75)

# ------------------------------------------------------------
# Check files
# ------------------------------------------------------------

print("\nChecking dataset files...")

required_files = [
    DATABASE_FILE,
    SCP_FILE,
    os.path.join(DATASET_PATH, "records100"),
    os.path.join(DATASET_PATH, "records500"),
]

for path in required_files:
    exists = os.path.exists(path)
    print(f"{'OK' if exists else 'MISSING'} : {path}")

# ------------------------------------------------------------
# Load database
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("LOADING PTB-XL DATABASE")
print("=" * 75)

df = pd.read_csv(DATABASE_FILE)

print(f"\nNumber of records: {len(df)}")
print(f"Number of columns: {len(df.columns)}")

print("\nColumns:")
for col in df.columns:
    print(f" - {col}")

# ------------------------------------------------------------
# Basic information
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("BASIC DATASET INFORMATION")
print("=" * 75)

print("\nPatient ID count:")
print(df["patient_id"].nunique())

print("\nSex distribution:")
print(df["sex"].value_counts(dropna=False))

print("\nAge statistics:")
print(df["age"].describe())

# ------------------------------------------------------------
# Diagnostic superclass
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("DIAGNOSTIC SUPERCLASS DISTRIBUTION")
print("=" * 75)

if "scp_codes" in df.columns:

    superclass_counter = Counter()

    for value in df["scp_codes"].dropna():

        try:
            codes = ast.literal_eval(value)

            for code in codes.keys():
                superclass_counter[code] += 1

        except Exception:
            pass

    print("\nTop diagnostic codes:")

    for code, count in superclass_counter.most_common(30):
        print(f"{code:15s} {count}")

# ------------------------------------------------------------
# Load SCP statements
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("SCP STATEMENTS")
print("=" * 75)

scp_df = pd.read_csv(SCP_FILE)

print("\nSCP columns:")
for col in scp_df.columns:
    print(f" - {col}")

print("\nFirst SCP statements:")
print(scp_df.head(20).to_string())

# ------------------------------------------------------------
# Diagnostic class information
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("PTB-XL DIAGNOSTIC LABEL ANALYSIS")
print("=" * 75)

if "scp_codes" in df.columns:

    diagnostic_counter = Counter()

    for value in df["scp_codes"].dropna():

        try:
            codes = ast.literal_eval(value)

            for code, probability in codes.items():

                # Only count reasonably reliable annotations
                if probability >= 0:
                    diagnostic_counter[code] += 1

        except Exception:
            pass

    print("\nNumber of unique diagnostic codes:")
    print(len(diagnostic_counter))

    print("\nMost common diagnostic codes:")

    for code, count in diagnostic_counter.most_common(50):
        print(f"{code:15s} {count}")

# ------------------------------------------------------------
# Signal file information
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("ECG SIGNAL FILES")
print("=" * 75)

records100 = os.path.join(DATASET_PATH, "records100")
records500 = os.path.join(DATASET_PATH, "records500")

if os.path.exists(records100):

    files100 = []

    for root, dirs, files in os.walk(records100):
        for file in files:
            files100.append(os.path.join(root, file))

    print(f"\nrecords100 files: {len(files100)}")

if os.path.exists(records500):

    files500 = []

    for root, dirs, files in os.walk(records500):
        for file in files:
            files500.append(os.path.join(root, file))

    print(f"records500 files: {len(files500)}")

# ------------------------------------------------------------
# Filename examples
# ------------------------------------------------------------

print("\nExample records100 files:")

if os.path.exists(records100):

    count = 0

    for root, dirs, files in os.walk(records100):

        for file in files:

            print(os.path.join(root, file))

            count += 1

            if count >= 10:
                break

        if count >= 10:
            break

print("\nExample records500 files:")

if os.path.exists(records500):

    count = 0

    for root, dirs, files in os.walk(records500):

        for file in files:

            print(os.path.join(root, file))

            count += 1

            if count >= 10:
                break

        if count >= 10:
            break

# ------------------------------------------------------------
# Final
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("PTB-XL INSPECTION COMPLETE")
print("=" * 75)