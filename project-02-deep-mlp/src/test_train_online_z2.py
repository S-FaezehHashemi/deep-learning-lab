
import numpy as np

from data_z2 import prepare_z2_data
from model_z2 import DeepMLP


# Prepare dataset
data = prepare_z2_data(
    n_samples=20000,
    seed=42
)

# Create model
model = DeepMLP(
    input_size=3,
    hidden1_size=5,
    hidden2_size=10,
    output_size=1,
    use_bias=True,
    seed=42
)

# Train using online BP
history = model.train_online(
    data["X_train"],
    data["y_train"],
    data["X_val"],
    data["y_val"],
    epochs=10,
    learning_rate=0.001
)

# Evaluate on test data
test_pred = model.forward(data["X_test"])

test_loss = model.calculate_loss(
    data["y_test"],
    test_pred
)

print("\n========== BP TEST RESULTS ==========")
print("Best Epoch:", history["best_epoch"])
print("Best Validation Loss:", history["best_val_loss"])
print("Test Loss:", test_loss)

# Basic checks
assert np.isfinite(test_loss)
assert np.isfinite(history["best_val_loss"])
assert len(history["train_loss"]) == 10
assert len(history["val_loss"]) == 10

print("\nAll BP training tests passed!")
