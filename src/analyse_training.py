import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

file_path = Path("../Training_Results/training_history.csv")

df = pd.read_csv(file_path)

print("=" * 55)
print("TRAINING PERFORMANCE ANALYSIS")
print("=" * 55)

print("\nTotal epochs:", len(df))

print("\nTraining history:")
print(df.to_string(index=False))

# Best epoch
best_index = df["validation_dice"].idxmax()
best_row = df.loc[best_index]

print("\nBEST EPOCH")
print("Epoch:", int(best_row["epoch"]))
print("Validation Dice:", best_row["validation_dice"])

print("\nCLASS-WISE DICE")
print("WT:", best_row["WT_dice"])
print("TC:", best_row["TC_dice"])
print("ET:", best_row["ET_dice"])

print("\nFINAL TRAINING LOSS:", df.iloc[-1]["training_loss"])

# Training loss graph
plt.figure(figsize=(9, 5))
plt.plot(df["epoch"], df["training_loss"], marker="o")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Training Loss")
plt.grid()
plt.savefig("../Training_Results/training_loss.png", dpi=200)
plt.show()

# Validation Dice graph
plt.figure(figsize=(9, 5))
plt.plot(df["epoch"], df["validation_dice"], marker="o")
plt.xlabel("Epoch")
plt.ylabel("Validation Dice")
plt.title("Validation Dice")
plt.grid()
plt.savefig("../Training_Results/validation_dice.png", dpi=200)
plt.show()
