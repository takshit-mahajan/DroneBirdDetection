import pandas as pd
import matplotlib.pyplot as plt

# Load CSV
df = pd.read_csv("results.csv")

# Extract columns
epochs = df['epoch']
loss = df['loss']
accuracy = df['accuracy']

# Create figure
plt.figure(figsize=(10,5))

# Plot Loss vs Epoch
plt.subplot(1, 2, 1)
plt.plot(epochs, loss, marker='o')
plt.title("Loss vs Epoch")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid()

# Plot Accuracy vs Epoch
plt.subplot(1, 2, 2)
plt.plot(epochs, accuracy, marker='o')
plt.title("Accuracy vs Epoch")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid()

# Adjust layout
plt.tight_layout()

# Save the figure
plt.savefig("training_graph.png")

# Show plot
plt.show()