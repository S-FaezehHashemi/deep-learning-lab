
import numpy as np
import csv
from pathlib import Path
from data_z2 import prepare_z2_data
from model_z2 import DeepMLP

data = prepare_z2_data( n_samples=20000,seed=42)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]


# تنظیمات ازمایش
hidden2_sizes = [5, 10, 15, 20, 30, 40]

learning_rate = 0.09
epochs = 1000

results = []
all_histories = {}

# اجرای ازمایش ها
for neurons in hidden2_sizes:

    print("\n" + "=" * 55)
    print(f"Testing Hidden Layer 2: {neurons} neurons")
    print("=" * 55)

    model = DeepMLP(
        input_size=3,
        hidden1_size=5,
        hidden2_size=neurons,
        output_size=1,
        use_bias=True,
        seed=42
    )

    history = model.train_with_validation(
        X_train,
        y_train,
        X_val,
        y_val,
        epochs=epochs,
        learning_rate=learning_rate
    )
    all_histories[neurons] = history
    print("Neurons:", neurons)
    print("History keys:", history.keys())
    print("Validation loss length:", len(history["val_loss"]))
    best_epoch = history["best_epoch"]
    best_val_loss = history["best_val_loss"]

    best_train_loss = history["train_loss"][best_epoch - 1]

    # ارزیابی بهترین مدل تست شده روی داده های تست
    test_pred = model.forward(X_test)
    test_loss = model.calculate_loss(y_test, test_pred)

    results.append({
        "neurons": neurons,
        "best_epoch": best_epoch,
        "train_loss": best_train_loss,
        "val_loss": best_val_loss,
        "test_loss": test_loss
    })


# نمایش نتایج
print("\n" + "=" * 75)
print("FBP HIDDEN NEURON EXPERIMENT RESULTS")
print("=" * 75)

print(f"{'Neurons':<12}"f"{'Best Epoch':<14}"f"{'Train Loss':<16}"f"{'Val Loss':<16}"f"{'Test Loss':<16}")

for result in results:

    print(f"{result['neurons']:<12}"f"{result['best_epoch']:<14}"f"{result['train_loss']:<16.8f}"f"{result['val_loss']:<16.8f}" f"{result['test_loss']:<16.8f}")


# پیدا کردن بهترین معماری
best_result = min( results, key=lambda item: item["val_loss"])
print("\nBest Hidden Layer 2 Size:", best_result["neurons"])
print("Best Validation Loss:", best_result["val_loss"])
print("Best Epoch:", best_result["best_epoch"])
print("Test Loss:", best_result["test_loss"])


# سیو نتایج ازمایش
results_dir = Path(__file__).resolve().parent.parent / "results"
results_dir.mkdir(parents=True, exist_ok=True)

csv_path = results_dir / "z2_fbp_neuron_results.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "neurons",
            "best_epoch",
            "train_loss",
            "val_loss",
            "test_loss"
        ]
    )
    writer.writeheader()
    writer.writerows(results)

print(f"\nResults saved to: {csv_path}")

# ذخیره کردن نمودار های اموزش و validation

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 7))

for neurons, history in all_histories.items():
    val_losses = history["val_loss"]

    plt.plot(range(1, len(val_losses) + 1), val_losses, label=f"{neurons} neurons")

plt.xlabel("Epoch")
plt.ylabel("Validation MSE Loss")
plt.title("FBP: Effect of Hidden Layer 2 Neurons")
plt.legend()
plt.grid(True)
plt.tight_layout()

plot_path = results_dir / "z2_fbp_neuron_validation_curves.png"

plt.savefig(plot_path, dpi=300)
plt.show()
plt.close()

print(f"Validation curves saved to: {plot_path}")

