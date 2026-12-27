import numpy as np
import os

print("=" * 70)
print("PTB ECG SIGNAL NORMALIZATION")
print("=" * 70)

# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

input_path = r"dataset_analysis\ptb\preprocessed\X_ptb_final.npy"

output_path = r"dataset_analysis\ptb\preprocessed\X_ptb_normalized.npy"

# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------

print("\nLoading PTB ECG data...")

X = np.load(input_path).astype(np.float32)

print("Original shape:", X.shape)

# Expected:
# (516, 12, 5000)

# ---------------------------------------------------------
# Check original data
# ---------------------------------------------------------

print("\nOriginal statistics:")

print("Min:", X.min())
print("Max:", X.max())
print("Mean:", X.mean())
print("Std:", X.std())

print("NaN:", np.isnan(X).sum())
print("Inf:", np.isinf(X).sum())

# ---------------------------------------------------------
# Per-record, per-lead normalization
# ---------------------------------------------------------

print("\nApplying per-record per-lead normalization...")

# Mean across time
mean = np.mean(X, axis=2, keepdims=True)

# Standard deviation across time
std = np.std(X, axis=2, keepdims=True)

# Prevent division by zero
std = np.where(std < 1e-8, 1.0, std)

# Z-score normalization
X_normalized = (X - mean) / std

X_normalized = X_normalized.astype(np.float32)

# ---------------------------------------------------------
# Verify
# ---------------------------------------------------------

print("\nNormalized statistics:")

print("Min:", X_normalized.min())
print("Max:", X_normalized.max())
print("Mean:", X_normalized.mean())
print("Std:", X_normalized.std())

print("NaN:", np.isnan(X_normalized).sum())
print("Inf:", np.isinf(X_normalized).sum())

# ---------------------------------------------------------
# Save
# ---------------------------------------------------------

np.save(output_path, X_normalized)

print("\nSaved:")
print(output_path)

print("\nFinal shape:")
print(X_normalized.shape)

print("\nNormalization complete.")
print("=" * 70)