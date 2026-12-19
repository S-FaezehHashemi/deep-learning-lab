
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from data import generate_dataset
from model import MLP


# Experiment settings
HIDDEN_SIZE = 20
LEARNING_RATE = 0.001
EPOCHS = 1000
RANDOM_SEED = 42

# Generate dataset
X, y = generate_dataset(n_points=100, a=1, b=2)

# Split dataset
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=RANDOM_SEED
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=RANDOM_SEED
)

# Normalize inputs
X_train = X_train / 10.0
X_val = X_val / 10.0
X_test = X_test / 10.0

histories = {}
results = {}

# BP and FBP

for method in ["BP", "FBP"]:

    print(f"\nTraining with {method}...")

    if method == "BP":
        current_lr = 0.001
    else:
        current_lr = 0.2

    model = MLP(
        input_size=2,
        hidden_size=HIDDEN_SIZE,
        output_size=1,
        learning_rate=current_lr,
        use_bias=True,
        random_seed=RANDOM_SEED
    )

    if method == "BP":
        train_history, val_history = model.train_online(
            X_train,
            y_train,
            X_val,
            y_val,
            epochs=EPOCHS
        )
    else:
        train_history, val_history = model.train_with_validation(
            X_train,
            y_train,
            X_val,
            y_val,
            epochs=EPOCHS
        )

    best_epoch = int(np.argmin(val_history)) + 1

    histories[method] = {
        "train": train_history,
        "validation": val_history
    }

    results[method] = {
        "best_epoch": best_epoch,
        "best_validation_mse": float(np.min(val_history)),
        "final_training_mse": float(train_history[-1])
    }

    print("Best epoch:", best_epoch)
    print("Best validation MSE:", np.min(val_history))
    print("Final training MSE:", train_history[-1])


# Save results
os.makedirs("../results", exist_ok=True)

results_df = pd.DataFrame(results).T
results_df.index.name = "Method"

results_df.to_csv("../results/bp_vs_fbp.csv")

print("\nFinal Comparison:")
print(results_df)


# Plot training and validation curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for method in ["BP", "FBP"]:

    axes[0].plot(
        histories[method]["train"],
        label=method
    )

    axes[1].plot(
        histories[method]["validation"],
        label=method
    )

axes[0].set_title("Training MSE: BP vs FBP")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("MSE")
axes[0].legend()
axes[0].grid(True)

axes[1].set_title("Validation MSE: BP vs FBP")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("MSE")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("../results/bp_vs_fbp.png", dpi=300)
plt.show()

print("\nExperiment completed successfully!")

for method in ["BP", "FBP"]:
    train = histories[method]["train"]
    val = histories[method]["validation"]

    print(f"\n{method} convergence details:")
    print("Initial Train MSE:", train[0])
    print("Final Train MSE:", train[-1])
    print("Minimum Train MSE:", min(train))
    print("Initial Validation MSE:", val[0])
    print("Final Validation MSE:", val[-1])
    print("Minimum Validation MSE:", min(val))