
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_z2 import prepare_z2_data
from model_z2 import DeepMLP

data = prepare_z2_data( n_samples=20000,seed=42)

hidden2_sizes = [5, 10, 15, 20, 30, 40]

learning_rate = 0.01
epochs = 100

results = []
all_histories = {}

for neurons in hidden2_sizes:

    print("\n" + "=" * 55)
    print(f"Testing BP Hidden Layer 2: {neurons} neurons")
    print("=" * 55)

    model = DeepMLP(
        input_size=3,
        hidden1_size=5,
        hidden2_size=neurons,
        output_size=1,
        use_bias=True,
        seed=42
    )

    history = model.train_online(
        data["X_train"],
        data["y_train"],
        data["X_val"],
        data["y_val"],
        epochs=epochs,
        learning_rate=learning_rate
    )

    # ارزیابی بهترین مدل 
    test_pred = model.forward(data["X_test"])
    test_loss = model.calculate_loss(data["y_test"], test_pred)

    best_epoch = history["best_epoch"]
    best_val_loss = history["best_val_loss"]
    best_train_loss = history["train_loss"][best_epoch - 1]

    results.append({
        "hidden2_neurons": neurons,
        "best_epoch": best_epoch,
        "train_loss": best_train_loss,
        "val_loss": best_val_loss,
        "test_loss": test_loss
    })

    all_histories[neurons] = history

    print(f"Best Epoch: {best_epoch}")
    print(f"Best Validation Loss: {best_val_loss:.8f}")
    print(f"Test Loss: {test_loss:.8f}")


# ذخیره نتایج
results_df = pd.DataFrame(results)
results_df.to_csv("../results/z2_bp_neuron_results.csv",index=False)

print("\n========== BP HIDDEN NEURON RESULTS ==========")
print(results_df.to_string(index=False))


# پیداکردن بهترین معماری
best_result = results_df.loc[results_df["val_loss"].idxmin()]
print("\nBest Hidden Layer 2 Size:",int(best_result["hidden2_neurons"]))
print("Best Validation Loss:",best_result["val_loss"])
print("Best Epoch:",int(best_result["best_epoch"]))
print("Test Loss:",best_result["test_loss"])


# نمودار validation loss 
plt.figure(figsize=(10, 6))

for neurons, history in all_histories.items():

    plt.plot(history["val_loss"],label=f"{neurons} neurons")

plt.xlabel("Epoch")
plt.ylabel("Validation Loss")
plt.title("BP Hidden Neuron Comparison - Z2")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig("../results/z2_bp_neuron_comparison.png",dpi=300)

plt.show()

print("\nResults saved successfully.")
