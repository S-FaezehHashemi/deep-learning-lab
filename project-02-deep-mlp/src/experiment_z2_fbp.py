
import numpy as np

from data_z2 import prepare_z2_data
from model_z2 import DeepMLP

data = prepare_z2_data( n_samples=20000,seed=42)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]


# ساخت شبکه عصبی
model = DeepMLP(
    input_size=3,
    hidden1_size=5,
    hidden2_size=10,
    output_size=1,
    use_bias=True,
    seed=42
)


# train  با  FBP

epochs = 1000
learning_rate = 0.01

history = model.train_with_validation(
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=epochs,
    learning_rate=learning_rate
)


# تست مدل روی داده های تست
y_test_pred = model.forward(X_test)
test_loss = model.calculate_loss(y_test,y_test_pred)

# پیداکردن ایپاک بهینه
best_epoch = int(np.argmin(history["val_loss"]) + 1)
best_val_loss = min(history["val_loss"])
best_train_loss = history["train_loss"][best_epoch - 1]

# نمایش نتایج
print("\n========== FBP RESULTS ==========")

print(f"Hidden layer 1 neurons: 5")
print(f"Hidden layer 2 neurons: 10")
print(f"Learning rate: {learning_rate}")
print(f"Epochs: {epochs}")

print(f"\nBest epoch: {best_epoch}")
print(f"Best training loss: {best_train_loss:.8f}")
print(f"Best validation loss: {best_val_loss:.8f}")

print(f"\nFinal training loss: {history['train_loss'][-1]:.8f}")
print(f"Final validation loss: {history['val_loss'][-1]:.8f}")
print(f"Test loss: {test_loss:.8f}")
print("=================================")
