
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split

from data import generate_dataset
from model import MLP


# تولید دیتاست
X, y = generate_dataset(n_points=100, a=1, b=2)
X = X / 10.0

# جدا کردن دیتاها
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, shuffle=True)

X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50,random_state=42, shuffle=True)

# تنظیمات ازمایش
learning_rates = [0.003, 0.005, 0.0075, 0.01, 0.015]
hidden_size = 50
epochs = 2000
results = []
print("BP learning rate experiment started...\n")

for lr in learning_rates:

    print(f"Training BP with learning rate = {lr}...")

    model = MLP(
        input_size=2,
        hidden_size=hidden_size,
        output_size=1,
        learning_rate=lr,
        use_bias=True,
        random_seed=42
    )

    train_history, val_history = model.train_online(X_train, y_train,X_val, y_val,epochs=epochs)
    best_epoch = int(np.argmin(val_history)) + 1
    best_val_mse = float(np.min(val_history))

    results.append({ "Learning Rate": lr, "Best Epoch": best_epoch, "Best Validation MSE": best_val_mse})

    print(f"Best Epoch: {best_epoch}")
    print(f"Best Validation MSE: {best_val_mse:.8f}\n")


# نمایش نتایج
results_df = pd.DataFrame(results)

print("\n========== BP Learning Rate Results ==========")
print(results_df.to_string(index=False))

best_index = results_df["Best Validation MSE"].idxmin()
best_result = results_df.loc[best_index]

print("\nBest Learning Rate:", best_result["Learning Rate"])


# سیو کردن نتایج
project_dir = Path(__file__).resolve().parents[1]
results_dir = project_dir / "results"
results_dir.mkdir(parents=True, exist_ok=True)

results_df.to_csv(results_dir / "learning_rate_bp_experiment.csv",index=False)
# نمودار نتایج
plt.figure(figsize=(9, 5))
plt.plot(results_df["Learning Rate"],results_df["Best Validation MSE"],marker="o")

plt.xscale("log")
plt.xlabel("Learning Rate")
plt.ylabel("Best Validation MSE")
plt.title("BP: Effect of Learning Rate on Z1")
plt.grid(True, alpha=0.3)

plt.savefig( results_dir / "learning_rate_bp_experiment.png", dpi=300, bbox_inches="tight")

plt.show()
plt.close()
print("\nResults saved successfully.")
