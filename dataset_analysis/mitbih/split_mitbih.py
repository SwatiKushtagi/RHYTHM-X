import os
import pandas as pd
from sklearn.model_selection import train_test_split

# ============================================================
# MIT-BIH DATASET SPLITTING
# RECORD-LEVEL SPLIT
# ============================================================

BASE_DIR = r"S:\ECG_Multimodel"

METADATA = os.path.join(
    BASE_DIR,
    "dataset_analysis",
    "mitbih",
    "preprocessed",
    "mitbih_processed_records.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "dataset_analysis",
    "mitbih",
    "splits"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("MIT-BIH DATASET SPLITTING")
print("=" * 60)

# ------------------------------------------------------------
# 1. Read metadata
# ------------------------------------------------------------

print("\nReading MIT-BIH metadata...")

df = pd.read_csv(METADATA)

print("Total samples:", len(df))
print("Columns:", df.columns.tolist())

# ------------------------------------------------------------
# 2. Check required columns
# ------------------------------------------------------------

required_columns = [
    "record",
    "class",
    "signal_file"
]

print("\nChecking required columns...")

for col in required_columns:
    if col in df.columns:
        print(f"[OK] {col}")
    else:
        raise ValueError(f"[ERROR] Missing required column: {col}")

# ------------------------------------------------------------
# 3. Find unique records
# ------------------------------------------------------------

print("\nFinding unique records...")

records = df["record"].unique()

print("Unique records:", len(records))

# ------------------------------------------------------------
# 4. Determine dominant class for every record
# ------------------------------------------------------------

record_classes = (
    df.groupby("record")["class"]
    .agg(lambda x: x.value_counts().index[0])
    .reset_index()
)

print("\nRecord-level class distribution:")
print(record_classes["class"].value_counts())

# ------------------------------------------------------------
# 5. Separate rare records
# ------------------------------------------------------------

class_counts = record_classes["class"].value_counts()

rare_classes = class_counts[class_counts < 3].index.tolist()

print("\nRare record-level classes:", rare_classes)

rare_records = record_classes[
    record_classes["class"].isin(rare_classes)
].copy()

normal_records = record_classes[
    ~record_classes["class"].isin(rare_classes)
].copy()

print("\nRare records:")
print(rare_records)

# ------------------------------------------------------------
# 6. Split normal records
# ------------------------------------------------------------

train_records, temp_records = train_test_split(
    normal_records,
    test_size=0.20,
    random_state=42,
    stratify=normal_records["class"]
)

# ------------------------------------------------------------
# 7. Split validation and test
# ------------------------------------------------------------

validation_records, test_records = train_test_split(
    temp_records,
    test_size=0.50,
    random_state=42,
    stratify=temp_records["class"]
)

# ------------------------------------------------------------
# 8. Add rare records to training
# ------------------------------------------------------------

train_records = pd.concat(
    [train_records, rare_records],
    ignore_index=True
)

# ------------------------------------------------------------
# 9. Convert to sets
# ------------------------------------------------------------

train_record_ids = set(train_records["record"])
validation_record_ids = set(validation_records["record"])
test_record_ids = set(test_records["record"])

# ------------------------------------------------------------
# 10. Create sample-level datasets
# ------------------------------------------------------------

train_df = df[
    df["record"].isin(train_record_ids)
].copy()

validation_df = df[
    df["record"].isin(validation_record_ids)
].copy()

test_df = df[
    df["record"].isin(test_record_ids)
].copy()

# ------------------------------------------------------------
# 11. Save split files
# ------------------------------------------------------------

train_path = os.path.join(
    OUTPUT_DIR,
    "mitbih_train.csv"
)

validation_path = os.path.join(
    OUTPUT_DIR,
    "mitbih_validation.csv"
)

test_path = os.path.join(
    OUTPUT_DIR,
    "mitbih_test.csv"
)

train_df.to_csv(train_path, index=False)
validation_df.to_csv(validation_path, index=False)
test_df.to_csv(test_path, index=False)

# ------------------------------------------------------------
# 12. Print split information
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("SPLIT RESULTS")
print("=" * 60)

print("\nTraining:")
print("Records :", len(train_record_ids))
print("Samples :", len(train_df))

print("\nValidation:")
print("Records :", len(validation_record_ids))
print("Samples :", len(validation_df))

print("\nTesting:")
print("Records :", len(test_record_ids))
print("Samples :", len(test_df))

print("\nTotal samples:")
print(
    len(train_df)
    + len(validation_df)
    + len(test_df)
)

# ------------------------------------------------------------
# 13. Class distributions
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("TRAIN CLASS DISTRIBUTION")
print("=" * 60)

print(train_df["class"].value_counts())

print("\n" + "=" * 60)
print("VALIDATION CLASS DISTRIBUTION")
print("=" * 60)

print(validation_df["class"].value_counts())

print("\n" + "=" * 60)
print("TEST CLASS DISTRIBUTION")
print("=" * 60)

print(test_df["class"].value_counts())

# ------------------------------------------------------------
# 14. Record-level class distribution
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("RECORD DISTRIBUTION")
print("=" * 60)

print("\nTraining records:")
print(
    train_records["class"].value_counts()
)

print("\nValidation records:")
print(
    validation_records["class"].value_counts()
)

print("\nTest records:")
print(
    test_records["class"].value_counts()
)

# ------------------------------------------------------------
# 15. Leakage check
# ------------------------------------------------------------

train_val_overlap = (
    train_record_ids.intersection(
        validation_record_ids
    )
)

train_test_overlap = (
    train_record_ids.intersection(
        test_record_ids
    )
)

val_test_overlap = (
    validation_record_ids.intersection(
        test_record_ids
    )
)

print("\n" + "=" * 60)
print("LEAKAGE CHECK")
print("=" * 60)

print(
    "Train <-> Validation overlap:",
    len(train_val_overlap)
)

print(
    "Train <-> Test overlap      :",
    len(train_test_overlap)
)

print(
    "Validation <-> Test overlap :",
    len(val_test_overlap)
)

if (
    len(train_val_overlap) == 0
    and len(train_test_overlap) == 0
    and len(val_test_overlap) == 0
):
    print("\n[SUCCESS] No record leakage detected.")
else:
    print("\n[ERROR] Record leakage detected!")

# ------------------------------------------------------------
# 16. Verify all samples accounted for
# ------------------------------------------------------------

total_split = (
    len(train_df)
    + len(validation_df)
    + len(test_df)
)

print("\nOriginal samples:", len(df))
print("Split samples   :", total_split)

if len(df) == total_split:
    print("[SUCCESS] All samples accounted for.")
else:
    print("[ERROR] Sample count mismatch!")

# ------------------------------------------------------------
# 17. Verify unique records
# ------------------------------------------------------------

total_records = (
    len(train_record_ids)
    + len(validation_record_ids)
    + len(test_record_ids)
)

print("\nOriginal records:", len(records))
print("Split records   :", total_records)

if len(records) == total_records:
    print("[SUCCESS] All records accounted for.")
else:
    print("[ERROR] Record count mismatch!")

# ------------------------------------------------------------
# 18. Output files
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("SPLIT FILES")
print("=" * 60)

print("\nTraining:")
print(train_path)

print("\nValidation:")
print(validation_path)

print("\nTesting:")
print(test_path)

print("\n" + "=" * 60)
print("MIT-BIH SPLITTING COMPLETED")
print("=" * 60)