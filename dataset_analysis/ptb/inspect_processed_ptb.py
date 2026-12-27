import numpy as np
import pandas as pd

X_path = r"dataset_analysis\ptb\preprocessed\X_ptb_final.npy"
y_path = r"dataset_analysis\ptb\preprocessed\y_ptb_final.npy"

X = np.load(X_path)
y = np.load(y_path)

print("=" * 70)
print("PTB PROCESSED DATA INSPECTION")
print("=" * 70)

print("\nX shape:")
print(X.shape)

print("\ny shape:")
print(y.shape)

print("\nData type:")
print(X.dtype)

print("\nNaN:")
print(np.isnan(X).sum())

print("\nInf:")
print(np.isinf(X).sum())

print("\nGlobal statistics:")
print("Min:", X.min())
print("Max:", X.max())
print("Mean:", X.mean())
print("Std:", X.std())

print("\nClass distribution:")

classes, counts = np.unique(y, return_counts=True)

for c, n in zip(classes, counts):
    print(f"Class {c}: {n}")

print("\nPer-lead statistics:")

for lead in range(X.shape[1]):

    lead_data = X[:, lead, :]

    print(
        f"Lead {lead + 1:02d}: "
        f"mean={lead_data.mean():.4f}, "
        f"std={lead_data.std():.4f}, "
        f"min={lead_data.min():.4f}, "
        f"max={lead_data.max():.4f}"
    )

print("\nPer-record statistics:")

record_mean = X.mean(axis=(1, 2))
record_std = X.std(axis=(1, 2))

print("Mean:")
print(
    "min =", record_mean.min(),
    "max =", record_mean.max(),
    "mean =", record_mean.mean()
)

print("Std:")
print(
    "min =", record_std.min(),
    "max =", record_std.max(),
    "mean =", record_std.mean()
)

print("\nInspection complete.")