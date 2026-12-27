import os
import numpy as np
import pandas as pd


BASE = r"S:\ECG_Multimodel"

EXTERNAL = os.path.join(BASE, "testing", "external")

MIT_DIR = os.path.join(EXTERNAL, "mitbih")
PTBXL_DIR = os.path.join(EXTERNAL, "ptbxl")

os.makedirs(MIT_DIR, exist_ok=True)
os.makedirs(PTBXL_DIR, exist_ok=True)


# ============================================================
# MIT-BIH
# ============================================================

print("\n==============================")
print("CREATING MIT-BIH DEMO FILES")
print("==============================")

mit_x = np.load(
    os.path.join(BASE, "datasets", "mitbih_processed", "X_test.npy")
)

mit_y = np.load(
    os.path.join(BASE, "datasets", "mitbih_processed", "y_test.npy")
)

mit_classes = {
    0: "normal",
    1: "supraventricular",
    2: "ventricular",
    3: "fusion",
    4: "unknown_paced",
}

for class_id, class_name in mit_classes.items():

    indices = np.where(mit_y == class_id)[0]

    if len(indices) == 0:
        print(f"[SKIP] MIT-BIH class {class_id}: no sample found")
        continue

    index = indices[0]

    signal = mit_x[index]

    signal = np.asarray(signal).reshape(-1, 1)

    output = os.path.join(
        MIT_DIR,
        f"demo_{class_name}.csv"
    )

    pd.DataFrame(signal).to_csv(
        output,
        index=False,
        header=False
    )

    print(
        f"[OK] {class_name:<20} "
        f"class={class_id} "
        f"index={index} "
        f"shape={signal.shape} "
        f"-> {output}"
    )


# ============================================================
# PTB-XL
# ============================================================

print("\n==============================")
print("CREATING PTB-XL DEMO FILES")
print("==============================")

ptbxl_x = np.load(
    os.path.join(BASE, "datasets", "ptbxl_processed", "X_test.npy")
)

ptbxl_y = np.load(
    os.path.join(BASE, "datasets", "ptbxl_processed", "y_test.npy")
)

ptbxl_classes = {
    0: "norm",
    1: "mi",
    2: "hyp",
    3: "cd",
    4: "sttc",
}

# Handle one-hot labels if necessary
if ptbxl_y.ndim > 1:
    ptbxl_labels = np.argmax(ptbxl_y, axis=1)
else:
    ptbxl_labels = ptbxl_y.astype(int)


for class_id, class_name in ptbxl_classes.items():

    indices = np.where(
        ptbxl_labels == class_id
    )[0]

    if len(indices) == 0:
        print(f"[SKIP] PTB-XL class {class_id}: no sample found")
        continue

    index = indices[0]

    signal = ptbxl_x[index]

    signal = np.asarray(signal)

    if signal.shape == (12, 5000):
        signal = signal.T

    output = os.path.join(
        PTBXL_DIR,
        f"demo_{class_name}.csv"
    )

    pd.DataFrame(signal).to_csv(
        output,
        index=False,
        header=False
    )

    print(
        f"[OK] {class_name:<20} "
        f"class={class_id} "
        f"index={index} "
        f"shape={signal.shape} "
        f"-> {output}"
    )


print("\n==============================")
print("DONE")
print("==============================")

print("\nMIT-BIH files:")
for file in os.listdir(MIT_DIR):
    print(" ", file)

print("\nPTB-XL files:")
for file in os.listdir(PTBXL_DIR):
    print(" ", file)