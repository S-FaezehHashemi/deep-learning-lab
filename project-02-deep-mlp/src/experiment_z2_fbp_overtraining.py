
import csv
from pathlib import Path

import matplotlib.pyplot as plt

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
hidden1_size = 5
hidden2_size = 10

learning_rate = 0.09
epochs = 1000

# ساخت مدل
model = DeepMLP(
    input_size=3,
    hidden1_size=hidden1_size,
    hidden2_size=hidden2_size,
    output_size=1,
    use_bias=True,
    seed=42
)


# train با  FBP
history = model.train_with_validation( X_train, y_train, X_val,y_val,epochs=epochs,learning_rate=learning_rate)

# Extract training history
train_losses = history["train_loss"]
val_losses = history["val_loss"]

best_epoch = history["best_epoch"]
best_val_loss = history["best_val_loss"]
best_train_loss = train_losses[best_epoch - 1]


# ارزیابی بهترین مدل روی دیتاهای تست
test_pred = model.forward(X_test)

test_loss = model.calculate_loss(y_test, test_pred)
# نمایش نتایج
print("\n" + "=" * 60)
print("FBP OVERTRAINING EXPERIMENT")
print("=" * 60)

print("Architecture: 3 - 5 - 10 - 1")
print("Learning rate:", learning_rate)
print("Total epochs:", epochs)
print("Best epoch:", best_epoch)
print("Best training loss:", best_train_loss)
print("Best validation loss:", best_val_loss)
print("Test loss:", test_loss)


# ساخت دایرکتوری برای نتایج
results_dir = Path(__file__).resolve().parent.parent / "results"
results_dir.mkdir(parents=True, exist_ok=True)


# سیو کردن csv 
csv_path = results_dir / "z2_fbp_overtraining_history.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([ "epoch", "train_loss", "validation_loss"])

    for epoch, (train_loss, val_loss) in enumerate(
        zip(train_losses, val_losses),
        start=1
    ):
        writer.writerow([ epoch, train_loss, val_loss])

print("\nLoss history saved to:", csv_path)

# نمودار training و validation losses
plt.figure(figsize=(12, 7))

plt.plot(range(1, len(train_losses) + 1), train_losses, label="Training Loss")
plt.plot(range(1, len(val_losses) + 1),val_losses,label="Validation Loss")
plt.axvline(x=best_epoch,linestyle="--",label=f"Best Epoch = {best_epoch}")
plt.scatter(best_epoch,best_val_loss,zorder=5,label="Best Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("FBP: Training and Validation Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()

plot_path = results_dir / "z2_fbp_overtraining.png"

plt.savefig(plot_path, dpi=300)
plt.show()
plt.close()

print("Overtraining plot saved to:", plot_path)
