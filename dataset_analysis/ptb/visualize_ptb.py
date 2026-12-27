import numpy as np
import matplotlib.pyplot as plt
import os

X = np.load(
    r"dataset_analysis\ptb\preprocessed\X_ptb_final.npy"
)

y = np.load(
    r"dataset_analysis\ptb\preprocessed\y_ptb_final.npy"
)

output_dir = r"dataset_analysis\ptb\plots"
os.makedirs(output_dir, exist_ok=True)

class_names = {
    0: "Sinus Rhythm",
    1: "Myocardial Infarction",
    2: "Coronary Artery Disease",
    3: "Other Cardiac Abnormality"
}

classes = sorted(np.unique(y))

for class_id in classes:

    indices = np.where(y == class_id)[0]

    if len(indices) == 0:
        continue

    index = indices[0]

    plt.figure(figsize=(14, 5))

    signal = X[index, 1, :]

    plt.plot(signal)

    plt.title(
        f"PTB ECG - {class_names[class_id]} "
        f"(Record index {index})"
    )

    plt.xlabel("Sample")
    plt.ylabel("Amplitude")

    plt.tight_layout()

    path = os.path.join(
        output_dir,
        f"class_{class_id}.png"
    )

    plt.savefig(path, dpi=150)
    plt.close()

    print("Saved:", path)

print("\nVisualization complete.")