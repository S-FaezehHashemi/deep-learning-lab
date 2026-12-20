
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split

from data import generate_dataset
from model import MLP


# 1. Generate dataset
X, y = generate_dataset(n_points=100, a=1, b=2)

# Normalize inputs
X = X / 10.0

# 2. Split into train, validation and test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, shuffle=True
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50,
    random_state=42, shuffle=True
)

# 3. Experiment settings
hidden_sizes = [5, 10, 20, 30, 50]
learning_rate = 0.2
epochs = 40000

results = []

print("FBP hidden neuron experiment started...\n")

# 4. Train and evaluate each model
for hidden_size in hidden_sizes:

    print(f"Training FBP with {hidden_size} hidden neurons...")

    model = MLP(
        input_size=2,
        hidden_size=hidden_size,
        output_size=1,
        learning_rate=learning_rate,
        use_bias=True,
        random_seed=42
    )

    train_history, val_history = model.train_with_validation(
        X_train, y_train,
        X_val, y_val,
        epochs=epochs
    )

    best_epoch = int(np.argmin(val_history)) + 1
    best_val_mse = float(np.min(val_history))

    results.append({
        "Hidden Neurons": hidden_size,
        "Best Epoch": best_epoch,
        "Best Validation MSE": best_val_mse
    })

    print(f"Best Epoch: {best_epoch}")
    print(f"Best Validation MSE: {best_val_mse:.8f}\n")


# 5. Display results
results_df = pd.DataFrame(results)

print("\n========== FBP Hidden Neuron Results ==========")
print(results_df.to_string(index=False))

best_index = results_df["Best Validation MSE"].idxmin()
best_result = results_df.loc[best_index]

print(
    "\nBest hidden neuron count:",
    int(best_result["Hidden Neurons"])
)


# 6. Save results
project_dir = Path(__file__).resolve().parents[1]
results_dir = project_dir / "results"
results_dir.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    results_dir / "hidden_neurons_fbp_experiment.csv",
    index=False
)


# 7. Plot results
plt.figure(figsize=(9, 5))

plt.plot(
    results_df["Hidden Neurons"],
    results_df["Best Validation MSE"],
    marker="o"
)

plt.xlabel("Number of Hidden Neurons")
plt.ylabel("Best Validation MSE")
plt.title("FBP: Effect of Hidden Neurons on Z1")
plt.xticks(hidden_sizes)
plt.grid(True, alpha=0.3)

plt.savefig(
    results_dir / "hidden_neurons_fbp_experiment.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("\nResults saved successfully!")
