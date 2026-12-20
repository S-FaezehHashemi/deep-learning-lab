
import numpy as np
from data_z2 import prepare_z2_data

data = prepare_z2_data(n_samples=20000, seed=42)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]

print("Training shapes:", X_train.shape, y_train.shape)
print("Validation shapes:", X_val.shape, y_val.shape)
print("Testing shapes:", X_test.shape, y_test.shape)

print("\nTarget mean before standardization:",data["y_mean"])
print("Target standard deviation:",data["y_std"])
print("\nTraining target mean after standardization:",np.mean(y_train))
print("Training target std after standardization:",np.std(y_train))

# اعتبار سنجی دیتاست
assert X_train.shape == (14000, 3)
assert X_val.shape == (3000, 3)
assert X_test.shape == (3000, 3)

assert y_train.shape == (14000, 1)
assert y_val.shape == (3000, 1)
assert y_test.shape == (3000, 1)

assert np.all(np.isfinite(X_train))
assert np.all(np.isfinite(y_train))
assert np.all(np.isfinite(X_val))
assert np.all(np.isfinite(y_val))
assert np.all(np.isfinite(X_test))
assert np.all(np.isfinite(y_test))

assert np.isclose(np.mean(y_train), 0, atol=1e-10)
assert np.isclose(np.std(y_train), 1, atol=1e-10)

print("\nAll dataset tests passed.")
