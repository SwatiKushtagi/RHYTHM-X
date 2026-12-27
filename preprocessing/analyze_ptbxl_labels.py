import os
import ast
import pandas as pd

# ============================================================
# PTB-XL LABEL ANALYSIS V1
# ============================================================

DATASET_DIR = r"S:\ptb-xl"
DATABASE_FILE = os.path.join(DATASET_DIR, "ptbxl_database.csv")
SCP_FILE = os.path.join(DATASET_DIR, "scp_statements.csv")

OUTPUT_DIR = r"S:\ECG_Multimodel\dataset_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 75)
print("PTB-XL LABEL ANALYSIS V1")
print("=" * 75)

# ------------------------------------------------------------
# 1. Load files
# ------------------------------------------------------------

print("\nLoading PTB-XL database...")

df = pd.read_csv(DATABASE_FILE)
scp = pd.read_csv(SCP_FILE)

print(f"Records: {len(df)}")
print(f"SCP statements: {len(scp)}")

# ------------------------------------------------------------
# 2. Build SCP -> diagnostic_class mapping
# ------------------------------------------------------------

print("\nBuilding diagnostic class mapping...")

scp = scp.dropna(subset=["diagnostic_class"])

scp_mapping = {}

for _, row in scp.iterrows():
    code = str(row["Unnamed: 0"]).strip()
    diagnostic_class = str(row["diagnostic_class"]).strip()

    if code:
        scp_mapping[code] = diagnostic_class

print("\nDiagnostic classes found:")

for cls in sorted(set(scp_mapping.values())):
    count = sum(1 for v in scp_mapping.values() if v == cls)
    print(f"{cls:10s}: {count}")

# ------------------------------------------------------------
# 3. Parse SCP codes
# ------------------------------------------------------------

print("\nParsing SCP codes...")

def parse_scp_codes(value):
    try:
        if pd.isna(value):
            return {}

        if isinstance(value, dict):
            return value

        return ast.literal_eval(value)

    except Exception:
        return {}


df["scp_dict"] = df["scp_codes"].apply(parse_scp_codes)

# ------------------------------------------------------------
# 4. Map every ECG to diagnostic classes
# ------------------------------------------------------------

def get_diagnostic_classes(scp_dict):
    classes = []

    for code in scp_dict.keys():

        code = str(code).strip()

        if code in scp_mapping:
            cls = scp_mapping[code]

            if cls not in classes:
                classes.append(cls)

    return classes


df["diagnostic_classes"] = df["scp_dict"].apply(
    get_diagnostic_classes
)

# ------------------------------------------------------------
# 5. Count diagnostic class combinations
# ------------------------------------------------------------

print("\nCalculating diagnostic combinations...")

df["class_combination"] = df["diagnostic_classes"].apply(
    lambda x: "+".join(sorted(x)) if len(x) > 0 else "UNKNOWN"
)

combination_counts = (
    df["class_combination"]
    .value_counts()
    .reset_index()
)

combination_counts.columns = [
    "class_combination",
    "count"
]

print("\nTop diagnostic combinations:")

print(
    combination_counts.head(30).to_string(index=False)
)

# Save
combination_counts.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "ptbxl_multilabel_distribution.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 6. Single-class records
# ------------------------------------------------------------

df["num_diagnostic_classes"] = df[
    "diagnostic_classes"
].apply(len)

print("\nDiagnostic class count per ECG:")

print(
    df["num_diagnostic_classes"]
    .value_counts()
    .sort_index()
)

# ------------------------------------------------------------
# 7. Five target classes
# ------------------------------------------------------------

TARGET_CLASSES = [
    "NORM",
    "MI",
    "HYP",
    "CD",
    "STTC"
]

print("\nTarget classes:")
print(TARGET_CLASSES)

# ------------------------------------------------------------
# 8. Clean single-class dataset
# ------------------------------------------------------------

clean_df = df[
    (df["num_diagnostic_classes"] == 1)
].copy()

clean_df["diagnostic_class"] = clean_df[
    "diagnostic_classes"
].apply(lambda x: x[0] if len(x) == 1 else None)

clean_df = clean_df[
    clean_df["diagnostic_class"].isin(TARGET_CLASSES)
].copy()

print("\n" + "=" * 75)
print("CLEAN SINGLE-CLASS DATASET")
print("=" * 75)

print(f"\nTotal clean records: {len(clean_df)}")

print("\nClass distribution:")

class_distribution = (
    clean_df["diagnostic_class"]
    .value_counts()
    .reindex(TARGET_CLASSES, fill_value=0)
)

print(class_distribution)

# ------------------------------------------------------------
# 9. Save clean class distribution
# ------------------------------------------------------------

class_distribution_df = (
    class_distribution
    .reset_index()
)

class_distribution_df.columns = [
    "diagnostic_class",
    "count"
]

class_distribution_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "ptbxl_class_distribution.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 10. Fold distribution
# ------------------------------------------------------------

print("\nFold distribution of clean records:")

fold_distribution = pd.crosstab(
    clean_df["strat_fold"],
    clean_df["diagnostic_class"]
)

fold_distribution = fold_distribution.reindex(
    columns=TARGET_CLASSES,
    fill_value=0
)

print(fold_distribution)

# ------------------------------------------------------------
# 11. Save clean metadata
# ------------------------------------------------------------

save_columns = [
    "ecg_id",
    "patient_id",
    "age",
    "sex",
    "strat_fold",
    "filename_lr",
    "filename_hr",
    "diagnostic_class",
    "class_combination",
    "scp_codes"
]

clean_df[save_columns].to_csv(
    os.path.join(
        OUTPUT_DIR,
        "ptbxl_clean_singleclass.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 12. Summary
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("PTB-XL LABEL ANALYSIS COMPLETE")
print("=" * 75)

print("\nFiles created:")

print(
    "1. dataset_analysis\\ptbxl_multilabel_distribution.csv"
)

print(
    "2. dataset_analysis\\ptbxl_class_distribution.csv"
)

print(
    "3. dataset_analysis\\ptbxl_clean_singleclass.csv"
)

print("\nTarget classes:")
print("0 = NORM")
print("1 = MI")
print("2 = HYP")
print("3 = CD")
print("4 = STTC")

print("\nNext step:")
print("Review the class distribution before signal preprocessing.")

print("=" * 75)