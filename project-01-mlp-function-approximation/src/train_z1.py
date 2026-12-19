
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from data import generate_dataset, split_dataset
from model import MLP


# --------------------------------
# 1. Generate Z1 dataset
# --------------------------------

X, y = generate_dataset(
    n_points=100,
    a=1,
    b=2
)

X_train, X_test, y_train, y_test = split_dataset(
    X, y,
    test_size=0.30
)


# --------------------------------
# 2. Normalize input data
# --------------------------------

# Original input range: [-10, 10]
# Normalized input range: [-1, 1]

X_train = X_train / 10.0
X_test = X_test / 10.0


# --------------------------------
# 3. Create MLP model
# --------------------------------

model = MLP(
    input_size=2,
    hidden_size=10,
    output_size=1,
    learning_rate=0.01,
    use_bias=True,
    random_seed=42
)


# --------------------------------
# 4. Train the model
# --------------------------------

epochs = 1000

print("Training started...")

loss_history = model.train(
    X_train,
    y_train,
    epochs=epochs
)

print("Training completed!")


# --------------------------------
# 5. Evaluate the model
# --------------------------------

train_predictions = model.forward(X_train)
test_predictions = model.forward(X_test)

train_mse = model.calculate_loss(
    y_train,
    train_predictions
)

test_mse = model.calculate_loss(
    y_test,
    test_predictions
)


print("\n========== Model Evaluation ==========")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Hidden neurons:", model.hidden_size)
print("Learning rate:", model.learning_rate)
print("Epochs:", epochs)
print("Training MSE:", train_mse)
print("Testing MSE:", test_mse)


# --------------------------------
# 6. Plot training loss
# --------------------------------

project_dir = Path(__file__).resolve().parents[1]
results_dir = project_dir / "results"
results_dir.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(9, 6))

plt.plot(loss_history, label="Training MSE")

plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("MLP Training Loss - Z1 Function")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    results_dir / "z1_training_loss.png",
    dpi=300
)

plt.show()
plt.close()

print("\nTraining loss plot saved successfully!")
