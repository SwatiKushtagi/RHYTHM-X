import pandas as pd
import matplotlib.pyplot as plt

path = r"models\ptb_training_history_v2.csv"

df = pd.read_csv(path)

print(df.columns.tolist())
print(df.tail())

# ---------------------------------------------------------
# Accuracy
# ---------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    df["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    df["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("PTB CNN-BiLSTM V2 Accuracy")

plt.legend()
plt.grid(True)

plt.savefig(
    r"models\ptb_v2_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ---------------------------------------------------------
# Loss
# ---------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    df["loss"],
    label="Training Loss"
)

plt.plot(
    df["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("PTB CNN-BiLSTM V2 Loss")

plt.legend()
plt.grid(True)

plt.savefig(
    r"models\ptb_v2_loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved:")
print("models\\ptb_v2_accuracy.png")
print("models\\ptb_v2_loss.png")