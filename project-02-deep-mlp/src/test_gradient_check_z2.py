
import numpy as np
from model_z2 import DeepMLP


def numerical_gradient(model, X, y, parameter, index, epsilon=1e-5):
    original_value = parameter[index]
    parameter[index] = original_value + epsilon
    loss_plus = model.calculate_loss(y, model.forward(X))
    parameter[index] = original_value - epsilon
    loss_minus = model.calculate_loss(y, model.forward(X))
    parameter[index] = original_value
    return (loss_plus - loss_minus) / (2 * epsilon)


def test_gradient_check():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(5, 3))
    y = rng.normal(size=(5, 1))
    model = DeepMLP(seed=42)
    predictions = model.forward(X)
    analytical = model.backward(X, y, predictions)
    parameters = [model.W1, model.b1, model.W2, model.b2, model.W3, model.b3]
    max_relative_error = 0.0
    for parameter, analytical_gradient in zip(
        parameters, analytical
    ):
        for index in np.ndindex(parameter.shape):
            numerical = numerical_gradient(model, X, y, parameter, index)
            analytical_value = analytical_gradient[index]

            relative_error = abs(numerical - analytical_value) / max(1e-8,abs(numerical) + abs(analytical_value))
            max_relative_error = max(max_relative_error, relative_error)

    print("Maximum relative gradient error:",max_relative_error)

    assert max_relative_error < 1e-5, ("Gradient check failed.")

    print("Gradient checking passed.")


if __name__ == "__main__":
    test_gradient_check()
