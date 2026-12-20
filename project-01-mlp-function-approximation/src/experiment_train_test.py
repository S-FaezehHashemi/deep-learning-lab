
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split

from data import generate_dataset
from model import MLP


# 1. Generate Z1 dataset
X, y = generate_dataset(n_points=100, a=1, b=2)

# Normalize input features
X = X / 10.0

# 2. Split into training, validation and test sets
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    shuffle=True
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    shuffle=True
)

# 3. Create MLP model
model = MLP(
    input_size=2,
    hidden_size=20,
    output_size=1,
    learning_rate=0.2,
    use_bias=True,
    random_seed=42
)

epochs = 40000

train_history = []
val_history = []
test_history = []

print("Training started...")

# 4. Train using FBP and evaluate each epoch
for epoch in range(epochs):

    y_train_pred = model.forward(X_train)

    model.backward(X_train, y_train, y_train_pred)

    model.update_parameters()

    # Evaluate training data
    train_pred = model.forward(X_train)
    train_loss = model.calculate_loss(y_train, train_pred)

    # Evaluate validation data
    val_pred = model.forward(X_val)
    val_loss = model.calculate_loss(y_val, val_pred)

    # Evaluate test data (without updating weights)
    test_pred = model.forward(X_test)
    test_loss = model.calculate_loss(y_test, test_pred)

    train_history.append(train_loss)
    val_history.append(val_loss)
    test_history.append(test_loss)

print("Training completed!")

# 5. Find best epoch using validation loss
best_epoch = int(np.argmin(val_history)) + 1

print("\n========== Final Results ==========")
print("Best Epoch:", best_epoch)
print(f"Training MSE: {train_history[-1]:.8f}")
print(f"Validation MSE: {val_history[-1]:.8f}")
print(f"Test MSE: {test_history[-1]:.8f}")

# 6. Save results
project_dir = Path(__file__).resolve().parents[1]
results_dir = project_dir / "results"
results_dir.mkdir(parents=True, exist_ok=True)

history_df = pd.DataFrame({
    "Epoch": range(1, epochs + 1),
    "Training MSE": train_history,
    "Validation MSE": val_history,
    "Test MSE": test_history
})

history_df.to_csv(
    results_dir / "train_test_history.csv",
    index=False
)

# 7. Plot training and test curves
plt.figure(figsize=(10, 6))

plt.plot(
    range(1, epochs + 1),
    train_history,
    label="Training MSE"
)

plt.plot(
    range(1, epochs + 1),
    test_history,
    label="Test MSE"
)

plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("Training and Test Error - Z1 MLP")
plt.legend()
plt.grid(True, alpha=0.3)

plt.savefig(
    results_dir / "train_test_loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("\nResults and plot saved successfully!")
