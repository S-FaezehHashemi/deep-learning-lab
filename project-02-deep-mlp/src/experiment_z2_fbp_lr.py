

import numpy as np

from data_z2 import prepare_z2_data
from model_z2 import DeepMLP

data = prepare_z2_data(n_samples=20000, seed=42)
X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

learning_rates = [0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.15]
epochs = 1000

results = []


# تست اتاهای مختلف
for lr in learning_rates:

    print("\n" + "=" * 50)
    print(f"Testing Learning Rate: {lr}")
    print("=" * 50)

    model = DeepMLP(
        input_size=3,
        hidden1_size=5,
        hidden2_size=10,
        output_size=1,
        use_bias=True,
        seed=42
    )

    history = model.train_with_validation(X_train,y_train,X_val, y_val, epochs=epochs, learning_rate=lr)
    val_losses = np.asarray(history["val_loss"])

    if not np.all(np.isfinite(val_losses)):
        print("Training became unstable for this learning rate.")
        results.append((lr, np.nan, None))
        continue

    best_epoch = history["best_epoch"]
    best_val_loss = history["best_val_loss"]

    results.append((lr, best_val_loss, best_epoch))


# نمایش مقایسه ها
print("\n========== LEARNING RATE RESULTS ==========")
print(f"{'Learning Rate':<18}{'Best Val Loss':<20}{'Best Epoch'}")

for lr, loss, epoch in results:
    if np.isfinite(loss):
        print(f"{lr:<18}{loss:<20.8f}{epoch}")
    else:
        print(f"{lr:<18}{'Unstable':<20}{'-'}")

valid_results = [result for result in results if np.isfinite(result[1])]

if valid_results:
    best_result = min(valid_results, key=lambda item: item[1])

    print("\nBest Learning Rate:", best_result[0])
    print("Best Validation Loss:", best_result[1])
    print("Best Epoch:", best_result[2])

print("===========================================")
