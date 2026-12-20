
import numpy as np
from sklearn.model_selection import train_test_split

from functions_z2 import z2_function


def generate_z2_dataset(n_samples=20000, a=1, b=2, seed=42):
    """
    Generate random samples for the Z2 function.
    """

    rng = np.random.default_rng(seed)

    # Uniform random sampling in [-10, 10]
    X = rng.uniform(-10, 10, size=(n_samples, 3))

    x = X[:, 0]
    y = X[:, 1]
    u = X[:, 2]

    targets = z2_function(x, y, u, a, b)
    targets = targets.reshape(-1, 1)

    return X, targets


def prepare_z2_data(n_samples=20000, seed=42):
    """
    Generate, split, and normalize the Z2 dataset.
    """

    X, y = generate_z2_dataset(
        n_samples=n_samples,
        a=1,
        b=2,
        seed=seed
    )

    # Split: 70% train, 15% validation, 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.30,
        random_state=seed
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=seed
    )

    # Normalize inputs using the known input range
    X_train = X_train / 10.0
    X_val = X_val / 10.0
    X_test = X_test / 10.0

    # Standardize targets using training statistics only
    y_mean = np.mean(y_train)
    y_std = np.std(y_train)

    if y_std == 0:
        raise ValueError("Target standard deviation is zero.")

    y_train = (y_train - y_mean) / y_std
    y_val = (y_val - y_mean) / y_std
    y_test = (y_test - y_mean) / y_std

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "y_mean": y_mean,
        "y_std": y_std
    }
