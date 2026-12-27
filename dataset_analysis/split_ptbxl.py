import os
import pandas as pd


# ============================================================
# PTB-XL DATASET SPLITTING
# ============================================================

PROJECT_DIR = r"S:\ECG_Multimodel"

LABEL_FILE = os.path.join(
    PROJECT_DIR,
    "dataset_analysis",
    "ptbxl",
    "ptbxl_training_labels.csv"
)

PROCESSED_FILE = os.path.join(
    PROJECT_DIR,
    "dataset_analysis",
    "ptbxl",
    "preprocessed",
    "full",
    "ptbxl_processed_records.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "dataset_analysis",
    "ptbxl",
    "splits"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


print("=" * 70)
print("PTB-XL DATASET SPLITTING")
print("=" * 70)

print("\nReading PTB-XL labels...")

labels = pd.read_csv(LABEL_FILE)

print("Total records:", len(labels))


# ------------------------------------------------------------
# Check required columns
# ------------------------------------------------------------

required_columns = [
    "ecg_id",
    "patient_id",
    "class",
    "strat_fold"
]

print("\nChecking required columns...")

for col in required_columns:
    if col in labels.columns:
        print("[OK]", col)
    else:
        raise ValueError(f"Missing required column: {col}")


# ------------------------------------------------------------
# Read processed metadata
# ------------------------------------------------------------

print("\nReading processed metadata...")

processed = pd.read_csv(PROCESSED_FILE)

print("Processed records:", len(processed))


# ------------------------------------------------------------
# Merge information
# ------------------------------------------------------------

print("\nMerging patient and fold information...")

df = processed.merge(
    labels[["ecg_id", "patient_id", "strat_fold"]],
    on="ecg_id",
    how="left"
)

print("Merged records:", len(df))


# ------------------------------------------------------------
# Check missing values
# ------------------------------------------------------------

if df["patient_id"].isna().any():
    print("[WARNING] Missing patient IDs")

if df["strat_fold"].isna().any():
    print("[WARNING] Missing stratified folds")


# ------------------------------------------------------------
# Create splits
# ------------------------------------------------------------

train_df = df[df["strat_fold"].between(1, 8)].copy()

validation_df = df[df["strat_fold"] == 9].copy()

test_df = df[df["strat_fold"] == 10].copy()


print("\n" + "=" * 70)
print("DATASET SPLIT")
print("=" * 70)

print("\nTraining records   :", len(train_df))
print("Validation records :", len(validation_df))
print("Testing records    :", len(test_df))

print("\nTotal:", len(train_df) + len(validation_df) + len(test_df))


# ------------------------------------------------------------
# Class distributions
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("TRAINING CLASS DISTRIBUTION")
print("=" * 70)

print(train_df["class"].value_counts())


print("\n" + "=" * 70)
print("VALIDATION CLASS DISTRIBUTION")
print("=" * 70)

print(validation_df["class"].value_counts())


print("\n" + "=" * 70)
print("TEST CLASS DISTRIBUTION")
print("=" * 70)

print(test_df["class"].value_counts())


# ------------------------------------------------------------
# Save splits
# ------------------------------------------------------------

train_file = os.path.join(
    OUTPUT_DIR,
    "ptbxl_train.csv"
)

validation_file = os.path.join(
    OUTPUT_DIR,
    "ptbxl_validation.csv"
)

test_file = os.path.join(
    OUTPUT_DIR,
    "ptbxl_test.csv"
)


train_df.to_csv(train_file, index=False)

validation_df.to_csv(validation_file, index=False)

test_df.to_csv(test_file, index=False)


# ------------------------------------------------------------
# Patient leakage check
# ------------------------------------------------------------

train_patients = set(train_df["patient_id"])
validation_patients = set(validation_df["patient_id"])
test_patients = set(test_df["patient_id"])

train_val_overlap = train_patients.intersection(validation_patients)
train_test_overlap = train_patients.intersection(test_patients)
val_test_overlap = validation_patients.intersection(test_patients)


print("\n" + "=" * 70)
print("PATIENT LEAKAGE CHECK")
print("=" * 70)

print("Train ↔ Validation overlap:", len(train_val_overlap))
print("Train ↔ Test overlap      :", len(train_test_overlap))
print("Validation ↔ Test overlap :", len(val_test_overlap))


if (
    len(train_val_overlap) == 0
    and len(train_test_overlap) == 0
    and len(val_test_overlap) == 0
):
    print("\n[SUCCESS] No patient leakage detected.")
else:
    print("\n[WARNING] Patient overlap detected.")


# ------------------------------------------------------------
# Final output
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("OUTPUT FILES")
print("=" * 70)

print("\nTraining:")
print(train_file)

print("\nValidation:")
print(validation_file)

print("\nTesting:")
print(test_file)

print("\n" + "=" * 70)
print("PTB-XL DATASET SPLITTING COMPLETED")
print("=" * 70)