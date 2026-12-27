import os
import numpy as np
import pandas as pd
from scipy.io import loadmat

# ==========================================================
# PTB DIAGNOSTIC ECG PREPROCESSING
# ==========================================================

PROJECT = r"S:\ECG_Multimodel"
REPORT_FILE = os.path.join(PROJECT,
    "dataset_analysis","ptb","reports",
    "ptb_records_metadata.csv")

OUTPUT_DIR = os.path.join(PROJECT,
    "dataset_analysis","ptb","preprocessed","signals")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*70)
print("PTB DATASET PREPROCESSING")
print("="*70)

df = pd.read_csv(REPORT_FILE)

print("\nRecords:", len(df))

processed = []
errors = []

for i,row in df.iterrows():

    record = row["record"]

    if (i+1)%25==0 or i==0:
        print(f"[{i+1}/{len(df)}] {record}")

    try:

        mat = loadmat(row["mat_file"])

        key = [k for k in mat.keys() if not k.startswith("__")][0]

        signal = mat[key]

        # Shape -> (samples,12)
        if signal.shape[0]==12:
            signal = signal.T

        signal = signal.astype(np.float32)

        mean = np.mean(signal,axis=0)
        std = np.std(signal,axis=0)+1e-8

        signal = (signal-mean)/std

        save_name = record + ".npy"
        save_path = os.path.join(OUTPUT_DIR,save_name)

        np.save(save_path,signal)

        processed.append({
            "record":record,
            "signal_file":save_path,
            "samples":signal.shape[0],
            "leads":signal.shape[1],
            "sampling_frequency":row["sampling_frequency"],
            "diagnosis":row["diagnosis"],
            "age":row["age"],
            "sex":row["sex"]
        })

    except Exception as e:

        errors.append({
            "record":record,
            "error":str(e)
        })

processed_df = pd.DataFrame(processed)
error_df = pd.DataFrame(errors)

processed_df.to_csv(
    os.path.join(PROJECT,
        "dataset_analysis","ptb","preprocessed",
        "ptb_processed_records.csv"),
    index=False)

error_df.to_csv(
    os.path.join(PROJECT,
        "dataset_analysis","ptb","reports",
        "ptb_preprocess_errors.csv"),
    index=False)

print("\n"+"="*70)
print("PREPROCESSING SUMMARY")
print("="*70)

print("Processed:",len(processed_df))
print("Errors:",len(error_df))

print("\nSignals folder:")
print(OUTPUT_DIR)

print("\nMetadata:")
print(os.path.join(PROJECT,
    "dataset_analysis","ptb","preprocessed",
    "ptb_processed_records.csv"))