
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from data import generate_dataset
from model import MLP

X, y = generate_dataset(n_points=100, a=1, b=2)
X = X / 10.0

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, shuffle=True)

X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, shuffle=True)

# کانفیگ ها
hidden_size = 50
learning_rate = 0.015
epochs = 3000

results = []
histories = {}

# train کردن با بایاس و بدون بایاس

for use_bias in [True, False]:

    label = "With Bias" if use_bias else "Without Bias"

    print(f"\nTraining BP {label}...")

    model = MLP(
        input_size=2,
        hidden_size=hidden_size,
        output_size=1,
        learning_rate=learning_rate,
        use_bias=use_bias,
        random_seed=42
    )

    train_losses, val_losses = model.train_online(X_train,y_train,X_val,y_val,epochs=epochs)

    train_losses = np.array(train_losses)
    val_losses = np.array(val_losses)

    best_epoch = int(np.argmin(val_losses)) + 1
    best_val_mse = float(np.min(val_losses))

    # ارزیابی نهایی
    train_pred = model.forward(X_train)
    val_pred = model.forward(X_val)
    test_pred = model.forward(X_test)

    train_mse = model.calculate_loss(y_train, train_pred)
    val_mse = model.calculate_loss(y_val, val_pred)
    test_mse = model.calculate_loss(y_test, test_pred)

    results.append({"Bias": label,"Best Epoch": best_epoch,"Best Validation MSE": best_val_mse,"Training MSE": train_mse,"Validation MSE": val_mse,"Test MSE": test_mse})

    histories[label] = { "train": train_losses, "validation": val_losses}

    print("Best Epoch:", best_epoch)
    print("Best Validation MSE:", f"{best_val_mse:.8f}")
    print("Training MSE:", f"{train_mse:.8f}")
    print("Validation MSE:", f"{val_mse:.8f}")
    print("Test MSE:", f"{test_mse:.8f}")

# سیو مقادیر عددی

results_df = pd.DataFrame(results)

print("\n========== BP Bias Comparison ==========")
print(results_df.to_string(index=False))

results_dir = os.path.join("..", "results")
os.makedirs(results_dir, exist_ok=True)

results_df.to_csv(os.path.join(results_dir, "bias_comparison_bp.csv"),index=False)

# نمودار مقایسه validation loss 
plt.figure(figsize=(10, 6))

for label, history in histories.items():
    plt.plot( history["validation"], label=f"{label} - Validation" )

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("BP: Bias vs Without Bias")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(results_dir, "bias_comparison_bp.png"),
    dpi=300
)

plt.show()

print("\nResults saved successfully.")
