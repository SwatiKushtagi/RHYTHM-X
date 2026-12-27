from pathlib import Path
import pandas as pd
import ast
import sys


# ============================================================
# PTB-XL LABEL CREATION
# ============================================================

PTBXL_ROOT = Path(r"S:\ptb-xl")
DATABASE_FILE = PTBXL_ROOT / "ptbxl_database.csv"

OUTPUT_DIR = Path(__file__).resolve().parent / "ptbxl"

TRAINING_LABELS_FILE = OUTPUT_DIR / "ptbxl_training_labels.csv"
CLASS_DISTRIBUTION_FILE = OUTPUT_DIR / "ptbxl_class_distribution.csv"


# ============================================================
# CHECK DATABASE
# ============================================================

print("=" * 70)
print("PTB-XL LABEL CREATION")
print("=" * 70)

print("\nDatabase:")
print(DATABASE_FILE)

if not DATABASE_FILE.exists():
    print("\nERROR: PTB-XL database was not found.")
    sys.exit(1)

print("\nReading PTB-XL database...")

df = pd.read_csv(DATABASE_FILE)

print(f"Total records: {len(df)}")
print(f"Total columns: {len(df.columns)}")


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "ecg_id",
    "patient_id",
    "scp_codes",
    "filename_lr",
    "filename_hr"
]

print("\nChecking required columns...")

for column in required_columns:
    if column in df.columns:
        print(f"[OK] {column}")
    else:
        print(f"[ERROR] Missing column: {column}")


# ============================================================
# CLASSIFICATION FUNCTION
# ============================================================

def get_class(scp_codes):

    try:
        codes = ast.literal_eval(scp_codes)

        if not isinstance(codes, dict):
            return "Other_Abnormality"

    except Exception:
        return "Other_Abnormality"

    code_names = set(codes.keys())

    # --------------------------------------------------------
    # MYOCARDIAL INFARCTION
    # --------------------------------------------------------

    myocardial_codes = {
        "AMI",
        "IMI",
        "ASMI",
        "ILMI",
        "ALMI",
        "AMI",
        "INJAL",
        "INJAS",
        "INJIN",
        "INJLA",
        "INJIL",
        "INJAS",
        "INJIN"
    }

    if code_names.intersection(myocardial_codes):
        return "Myocardial_Infarction"

    # --------------------------------------------------------
    # CONDUCTION ABNORMALITY
    # --------------------------------------------------------

    conduction_codes = {
        "1AVB",
        "2AVB",
        "3AVB",
        "AVB",
        "LBBB",
        "CLBBB",
        "CRBBB",
        "IRBBB",
        "RBBB",
        "IVCD",
        "LAFB",
        "LPFB",
        "WPW"
    }

    if code_names.intersection(conduction_codes):
        return "Conduction_Abnormality"

    # --------------------------------------------------------
    # HYPERTROPHY
    # --------------------------------------------------------

    hypertrophy_codes = {
        "LVH",
        "VCLVH",
        "RVH",
        "LAE",
        "RAE",
        "LAO/LAE"
    }

    if code_names.intersection(hypertrophy_codes):
        return "Hypertrophy"

    # --------------------------------------------------------
    # NORMAL
    # --------------------------------------------------------

    if "NORM" in code_names:
        return "Normal"

    # --------------------------------------------------------
    # OTHER ABNORMALITY
    # --------------------------------------------------------

    return "Other_Abnormality"


# ============================================================
# CREATE LABELS
# ============================================================

print("\n" + "=" * 70)
print("CREATING CLASSIFICATION LABELS")
print("=" * 70)

df["class"] = df["scp_codes"].apply(get_class)


# ============================================================
# CHECK CLASS DISTRIBUTION
# ============================================================

print("\nClass distribution:")

class_counts = df["class"].value_counts()

print(class_counts.to_string())


# ============================================================
# CHECK WAVEFORM FILES
# ============================================================

print("\n" + "=" * 70)
print("WAVEFORM AVAILABILITY")
print("=" * 70)

available_lr = 0
available_hr = 0

missing_lr = 0
missing_hr = 0

lr_paths = []
hr_paths = []

for index, row in df.iterrows():

    # --------------------------------------------------------
    # LOW RESOLUTION FILE
    # --------------------------------------------------------

    lr_relative = str(row["filename_lr"])

    lr_path = PTBXL_ROOT / (lr_relative + ".hea")

    if lr_path.exists():
        available_lr += 1
        lr_paths.append(str(lr_path))
    else:
        missing_lr += 1
        lr_paths.append("")


    # --------------------------------------------------------
    # HIGH RESOLUTION FILE
    # --------------------------------------------------------

    hr_relative = str(row["filename_hr"])

    hr_path = PTBXL_ROOT / (hr_relative + ".hea")

    if hr_path.exists():
        available_hr += 1
        hr_paths.append(str(hr_path))
    else:
        missing_hr += 1
        hr_paths.append("")


df["waveform_lr"] = lr_paths
df["waveform_hr"] = hr_paths


print(f"\nLow-resolution waveforms available: {available_lr}")
print(f"Low-resolution waveforms missing:   {missing_lr}")

print(f"\nHigh-resolution waveforms available: {available_hr}")
print(f"High-resolution waveforms missing:   {missing_hr}")


# ============================================================
# KEEP USEFUL COLUMNS
# ============================================================

output_columns = [
    "ecg_id",
    "patient_id",
    "age",
    "sex",
    "recording_date",
    "scp_codes",
    "report",
    "infarction_stadium1",
    "infarction_stadium2",
    "filename_lr",
    "filename_hr",
    "waveform_lr",
    "waveform_hr",
    "class",
    "strat_fold"
]

output_columns = [
    column for column in output_columns
    if column in df.columns
]

training_df = df[output_columns].copy()


# ============================================================
# SAVE OUTPUT
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

training_df.to_csv(
    TRAINING_LABELS_FILE,
    index=False
)

class_distribution = (
    df["class"]
    .value_counts()
    .reset_index()
)

class_distribution.columns = [
    "Class",
    "Count"
]

class_distribution.to_csv(
    CLASS_DISTRIBUTION_FILE,
    index=False
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("OUTPUT FILES")
print("=" * 70)

print("\nTraining labels:")
print(TRAINING_LABELS_FILE)

print("\nClass distribution:")
print(CLASS_DISTRIBUTION_FILE)

print("\n" + "=" * 70)
print("PTB-XL LABEL CREATION COMPLETED")
print("=" * 70)