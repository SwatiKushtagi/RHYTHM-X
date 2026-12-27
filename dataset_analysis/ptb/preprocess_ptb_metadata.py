import os
import pandas as pd
import numpy as np

# ============================================================
# PATHS
# ============================================================

INPUT_FILE = r"dataset_analysis\ptb\reports\ptb_records_metadata.csv"

OUTPUT_DIR = r"dataset_analysis\ptb\preprocessed"
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "ptb_clean_metadata.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("PTB METADATA CLEANING")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print("\nOriginal records:", len(df))
print("Original columns:")
print(df.columns.tolist())


# ============================================================
# CLEAN COLUMN NAMES
# ============================================================

df.columns = df.columns.str.strip()


# ============================================================
# CLEAN AGE
# ============================================================

df["age"] = pd.to_numeric(
    df["age"],
    errors="coerce"
)


# ============================================================
# CLEAN SEX
# ============================================================

df["sex"] = (
    df["sex"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# Convert gender to numeric
# male = 1
# female = 0

df["gender_numeric"] = df["sex"].map({
    "male": 1,
    "female": 0
})


# ============================================================
# CLEAN DIAGNOSIS
# ============================================================

df["diagnosis"] = (
    df["diagnosis"]
    .astype("string")
    .str.strip()
)


# ============================================================
# PRIMARY DIAGNOSIS
# ============================================================

def get_primary_diagnosis(value):

    if pd.isna(value):
        return None

    codes = [
        x.strip()
        for x in str(value).split(",")
        if x.strip()
    ]

    if len(codes) == 0:
        return None

    return codes[0]


df["primary_diagnosis_code"] = (
    df["diagnosis"]
    .apply(get_primary_diagnosis)
)


# ============================================================
# DIAGNOSIS NAME MAPPING
# ============================================================

diagnosis_map = {

    "164865005":
        "Myocardial Infarction",

    "426783006":
        "Sinus Rhythm",

    "164896001":
        "Ventricular Fibrillation",

    "53741008":
        "Coronary Arteriosclerosis",

    "6374002":
        "Bundle Branch Block",

    "698247007":
        "Cardiac Arrhythmia",

    "164889003":
        "Atrial Fibrillation",

    "164890007":
        "Atrial Flutter",

    "266249003":
        "Other Cardiac Disorder",

    "84114007":
        "Other Cardiac Disorder",

    "368009":
        "Other Cardiac Disorder",

    "204384007":
        "Other Cardiac Disorder",

    "74390002":
        "Other Cardiac Disorder",

    "314208002":
        "Other Cardiac Disorder",

    "164895002":
        "Other ECG Abnormality",

    "164896001":
        "Ventricular Fibrillation",

    "282825002":
        "Other Cardiac Disorder",

    "427084000":
        "Other Cardiac Disorder",

    "164890007":
        "Atrial Flutter"
}


df["primary_diagnosis"] = (
    df["primary_diagnosis_code"]
    .map(diagnosis_map)
    .fillna("Other")
)


# ============================================================
# CREATE 5 BROAD CLASSES
# ============================================================

def create_class(row):

    diagnosis = str(row["diagnosis"])

    # Myocardial infarction
    if "164865005" in diagnosis:
        return "Myocardial Infarction"

    # Sinus rhythm
    if "426783006" in diagnosis:
        return "Sinus Rhythm"

    # Ventricular fibrillation
    if "164896001" in diagnosis:
        return "Ventricular Fibrillation"

    # Coronary artery disease
    if "53741008" in diagnosis:
        return "Coronary Artery Disease"

    # Other cardiac abnormality
    return "Other Cardiac Abnormality"


df["class_name"] = df.apply(
    create_class,
    axis=1
)


# ============================================================
# CLASS ID
# ============================================================

class_map = {
    "Sinus Rhythm": 0,
    "Myocardial Infarction": 1,
    "Coronary Artery Disease": 2,
    "Ventricular Fibrillation": 3,
    "Other Cardiac Abnormality": 4
}

df["class_id"] = df["class_name"].map(class_map)


# ============================================================
# HANDLE MISSING AGE
# ============================================================

age_median = df["age"].median()

print("\nMedian age:", age_median)

df["age_missing"] = df["age"].isna().astype(int)

df["age"] = df["age"].fillna(age_median)


# ============================================================
# HANDLE MISSING GENDER
# ============================================================

gender_mode = df["gender_numeric"].mode()[0]

print("Gender mode:", gender_mode)

df["gender_missing"] = (
    df["gender_numeric"]
    .isna()
    .astype(int)
)

df["gender_numeric"] = (
    df["gender_numeric"]
    .fillna(gender_mode)
)


# ============================================================
# NORMALIZED AGE
# ============================================================

age_min = df["age"].min()
age_max = df["age"].max()

df["age_normalized"] = (
    (df["age"] - age_min) /
    (age_max - age_min)
)


# ============================================================
# FINAL COLUMN ORDER
# ============================================================

columns = [

    "record",

    "hea_file",
    "mat_file",

    "samples",
    "leads",
    "sampling_frequency",

    "age",
    "age_normalized",
    "age_missing",

    "sex",
    "gender_numeric",
    "gender_missing",

    "diagnosis",
    "primary_diagnosis_code",
    "primary_diagnosis",

    "class_name",
    "class_id",

    "lead_names"
]

df = df[columns]


# ============================================================
# SAVE
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLEANING COMPLETE")
print("=" * 70)

print("\nOutput:")
print(OUTPUT_FILE)

print("\nTotal records:")
print(len(df))

print("\nAge:")
print("Missing originally:", df["age_missing"].sum())

print("\nGender:")
print(df["sex"].value_counts(dropna=False))

print("\nClasses:")
print(
    df[
        [
            "class_id",
            "class_name"
        ]
    ]
    .drop_duplicates()
    .sort_values("class_id")
    .to_string(index=False)
)

print("\nClass distribution:")
print(
    df["class_name"]
    .value_counts()
    .to_string()
)

print("\nFirst 20 records:")
print(
    df[
        [
            "record",
            "age",
            "sex",
            "diagnosis",
            "class_name",
            "class_id"
        ]
    ]
    .head(20)
    .to_string(index=False)
)

print("\n" + "=" * 70)