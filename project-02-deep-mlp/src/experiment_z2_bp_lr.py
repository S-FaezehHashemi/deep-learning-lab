
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_z2 import prepare_z2_data
from model_z2 import DeepMLP

data = prepare_z2_data( n_samples=20000, seed=42)
learning_rates = [0.005, 0.0075, 0.01, 0.015, 0.02]
epochs = 100

results = []
all_histories = {}

for lr in learning_rates:

    print("\n" + "=" * 55)
    print(f"Testing BP Learning Rate: {lr}")
    print("=" * 55)

    model = DeepMLP(
        input_size=3,
        hidden1_size=5,
        hidden2_size=10,
        output_size=1,
        use_bias=True,
        seed=42
    )

    try:
        history = model.train_online(
            data["X_train"],
            data["y_train"],
            data["X_val"],
            data["y_val"],
            epochs=epochs,
            learning_rate=lr
        )

        # ارزیابی بهترین مدل
        test_pred = model.forward(data["X_test"])
        test_loss = model.calculate_loss(data["y_test"], test_pred)
        best_epoch = history["best_epoch"]
        best_val_loss = history["best_val_loss"]
        best_train_loss = history["train_loss"][best_epoch - 1]

        results.append({
            "learning_rate": lr,
            "best_epoch": best_epoch,
            "train_loss": best_train_loss,
            "val_loss": best_val_loss,
            "test_loss": test_loss
        })

        all_histories[lr] = history

        print(f"Best Epoch: {best_epoch}")
        print(f"Best Validation Loss: {best_val_loss:.8f}")
        print(f"Test Loss: {test_loss:.8f}")

    except FloatingPointError as error:

        print(f"Training failed for LR={lr}: {error}")

        results.append({
            "learning_rate": lr,
            "best_epoch": None,
            "train_loss": np.nan,
            "val_loss": np.nan,
            "test_loss": np.nan
        })


# ذخیره نتایج
results_df = pd.DataFrame(results)

results_df.to_csv( "../results/z2_bp_lr_results.csv", index=False)

print("\n========== BP LEARNING RATE RESULTS ==========")
print(results_df.to_string(index=False))


# پیداکردن بهترین اتا
valid_results = results_df.dropna(subset=["val_loss"])

if not valid_results.empty:

    best_result = valid_results.loc[valid_results["val_loss"].idxmin()]

    print("\nBest Learning Rate:", best_result["learning_rate"])
    print("Best Validation Loss:", best_result["val_loss"])
    print("Best Epoch:", best_result["best_epoch"])


# نمودار validation loss 
plt.figure(figsize=(10, 6))

for lr, history in all_histories.items():

    plt.plot(history["val_loss"],label=f"LR = {lr}")

plt.xlabel("Epoch")
plt.ylabel("Validation Loss")
plt.title("BP Learning Rate Comparison - Z2")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "../results/z2_bp_lr_comparison.png",
    dpi=300
)

plt.show()

print("\nResults saved successfully.")
