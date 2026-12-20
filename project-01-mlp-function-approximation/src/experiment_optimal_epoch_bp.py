
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from data import generate_dataset
from model import MLP

X, y = generate_dataset(n_points=100, a=1, b=2)
X = X / 10.0

X_train, X_temp, y_train, y_temp = train_test_split( X, y, test_size=0.30, random_state=42, shuffle=True)

X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, shuffle=True)
# کانفیگ مدل
hidden_size = 50
learning_rate = 0.015
epochs = 3000

model = MLP(
    input_size=2,
    hidden_size=hidden_size,
    output_size=1,
    learning_rate=learning_rate,
    use_bias=True,
    random_seed=42
)

# train BP

print("BP optimal epoch experiment started...")
print(f"Hidden neurons: {hidden_size}")
print(f"Learning rate: {learning_rate}")
print(f"Epochs: {epochs}")

train_losses, val_losses = model.train_online( X_train, y_train, X_val, y_val,epochs=epochs)

# پیدا کردن ایپاک بهینه

best_epoch = int(np.argmin(val_losses)) + 1
best_val_loss = float(np.min(val_losses))

print("\n========== BP Optimal Epoch Results ==========")
print("Best Epoch:", best_epoch)
print("Best Validation MSE:", f"{best_val_loss:.8f}")

# ارزیابی نهایی

y_train_pred = model.forward(X_train)
y_val_pred = model.forward(X_val)
y_test_pred = model.forward(X_test)

train_mse = model.calculate_loss(y_train, y_train_pred)
val_mse = model.calculate_loss(y_val, y_val_pred)
test_mse = model.calculate_loss(y_test, y_test_pred)

print("\nFinal Model Evaluation:")
print("Training MSE:", f"{train_mse:.8f}")
print("Validation MSE:", f"{val_mse:.8f}")
print("Test MSE:", f"{test_mse:.8f}")


results_dir = os.path.join("..", "results")
os.makedirs(results_dir, exist_ok=True)

history_df = pd.DataFrame({"epoch": np.arange(1, epochs + 1),"train_loss": train_losses, "validation_loss": val_losses})

history_df.to_csv(os.path.join(results_dir, "bp_optimal_epoch_history.csv"),index=False)

# منحنی های یادگیری

plt.figure(figsize=(10, 6))

plt.plot(history_df["epoch"],history_df["train_loss"],label="Training Loss")

plt.plot(history_df["epoch"],history_df["validation_loss"],label="Validation Loss")

plt.axvline(best_epoch,linestyle="--",label=f"Best Epoch = {best_epoch}")

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("BP Training and Validation Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(os.path.join(results_dir, "bp_optimal_epoch.png"),dpi=300)
plt.show()
print("\nResults saved successfully.")
