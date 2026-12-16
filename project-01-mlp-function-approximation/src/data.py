
import numpy as np
from sklearn.model_selection import train_test_split

from functions import z1_function


def generate_dataset(n_points=100, a=1, b=2):
    """
    Generate a 2D dataset for the Z1 function.
    """

    # ساخت مقادیر  x  و y
    x_values = np.linspace(-10, 10, n_points)
    y_values = np.linspace(-10, 10, n_points)

    # ساخت شبکه دو بعدی و ساخت تمام ترکیبات   x و y
    X_grid, Y_grid = np.meshgrid(x_values, y_values)

    # محاسبه تابع  z1
    Z_grid = z1_function(X_grid, Y_grid, a, b)

    # تبدیل آرایه دو بعدی به یک بعدی برای ورودی دادن به شبکه
    X = np.column_stack((
        X_grid.ravel(),
        Y_grid.ravel()
    ))

    y = Z_grid.reshape(-1, 1)

    return X, y


def split_dataset(X, y, test_size=0.30):
    """
    Split dataset into training and testing sets.
    """

    return train_test_split( X,y, test_size=test_size,random_state=42,shuffle=True)


if __name__ == "__main__":

    X, y = generate_dataset()

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    print("Dataset generated successfully!")
    print("--------------------------------")
    print("Total samples:", len(X))
    print("Input shape:", X.shape)
    print("Output shape:", y.shape)

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("\nFirst input sample:", X[0])
    print("First output sample:", y[0])
