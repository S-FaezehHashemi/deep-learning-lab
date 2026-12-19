
import numpy as np
import pandas as pd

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
learning_rate = 0.01
epochs = 10000

results = []

print("Hidden neuron experiment started...\n")

# 4. Train and evaluate each model
for hidden_size in hidden_sizes:

    print(f"Training model with {hidden_size} hidden neurons...")

    model = MLP(
        input_size=2,
        hidden_size=hidden_size,
        output_size=1,
        learning_rate=learning_rate,
        use_bias=True,
        random_seed=42
    )

    model.train(X_train, y_train, epochs=epochs)

    # Validation evaluation
    val_predictions = model.forward(X_val)
    val_mse = model.calculate_loss(y_val, val_predictions)

    # Test evaluation
    test_predictions = model.forward(X_test)
    test_mse = model.calculate_loss(y_test, test_predictions)

    results.append({
        "Hidden Neurons": hidden_size,
        "Validation MSE": val_mse,
        "Test MSE": test_mse
    })

    print(f"Validation MSE: {val_mse:.8f}")
    print(f"Test MSE: {test_mse:.8f}\n")


# 5. Display results
results_df = pd.DataFrame(results)

print("\n========== Experiment Results ==========")
print(results_df.to_string(index=False))

best_index = results_df["Validation MSE"].idxmin()
best_result = results_df.loc[best_index]

print("\nBest hidden neuron count:",
      int(best_result["Hidden Neurons"]))

# 6. Save results
project_dir = Path(__file__).resolve().parents[1]
results_dir = project_dir / "results"
results_dir.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    results_dir / "hidden_neurons_experiment.csv",
    index=False
)

print("\nResults saved successfully!")
