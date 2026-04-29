# file name: mat.py

import pandas as pd
import matplotlib.pyplot as plt

# Load CSV
df = pd.read_csv("../../training/yolov8n_train/runs/yolov8n_train/results.csv")

# -----------------------------
# Accuracy Graph
# -----------------------------
plt.figure(figsize=(10,6))

plt.plot(df["epoch"], df["metrics/precision(B)"], label="Precision")
plt.plot(df["epoch"], df["metrics/recall(B)"], label="Recall")
plt.plot(df["epoch"], df["metrics/mAP50(B)"], label="mAP50")
plt.plot(df["epoch"], df["metrics/mAP50-95(B)"], label="mAP50-95")

plt.title("Accuracy Metrics vs Epoch")
plt.xlabel("Epoch")
plt.ylabel("Score")
plt.legend()
plt.grid(True)
plt.tight_layout()

# Save in same folder
plt.savefig("accuracy_vs_epoch.png", dpi=300)
plt.show()

# -----------------------------
# Loss Graph
# -----------------------------
plt.figure(figsize=(10,6))

plt.plot(df["epoch"], df["train/box_loss"], label="Train Box Loss")
plt.plot(df["epoch"], df["train/cls_loss"], label="Train Cls Loss")
plt.plot(df["epoch"], df["train/dfl_loss"], label="Train DFL Loss")

plt.plot(df["epoch"], df["val/box_loss"], label="Val Box Loss", linestyle="--")
plt.plot(df["epoch"], df["val/cls_loss"], label="Val Cls Loss", linestyle="--")
plt.plot(df["epoch"], df["val/dfl_loss"], label="Val DFL Loss", linestyle="--")

plt.title("Loss Curves vs Epoch")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()

# Save in same folder
plt.savefig("loss_vs_epoch.png", dpi=300)
plt.show()