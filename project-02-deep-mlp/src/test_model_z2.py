
import numpy as np
from model_z2 import DeepMLP


def test_model_architecture():
    model = DeepMLP(
        input_size=3,
        hidden1_size=5,
        hidden2_size=10,
        output_size=1,
        seed=42
    )

    assert model.W1.shape == (3, 5)
    assert model.W2.shape == (5, 10)
    assert model.W3.shape == (10, 1)

    print("Architecture test passed.")


def test_forward_propagation():
    model = DeepMLP(seed=42)

    X = np.random.default_rng(42).normal(size=(8, 3))
    predictions = model.forward(X)

    assert predictions.shape == (8, 1)
    assert np.all(np.isfinite(predictions))

    print("Forward propagation test passed!")


def test_backward_propagation():
    model = DeepMLP(seed=42)

    X = np.random.default_rng(42).normal(size=(8, 3))
    y = np.random.default_rng(43).normal(size=(8, 1))

    predictions = model.forward(X)
    gradients = model.backward(X, y, predictions)

    assert len(gradients) == 6

    expected_shapes = [
        (3, 5), (1, 5),
        (5, 10), (1, 10),
        (10, 1), (1, 1)
    ]

    for gradient, expected_shape in zip(
        gradients, expected_shapes
    ):
        assert gradient.shape == expected_shape
        assert np.all(np.isfinite(gradient))

    print("Backward propagation test passed!")


def test_training_step():
    model = DeepMLP(seed=42)

    X = np.random.default_rng(42).normal(size=(20, 3))
    y = np.random.default_rng(43).normal(size=(20, 1))

    initial_predictions = model.forward(X)
    initial_loss = model.calculate_loss(y, initial_predictions)

    gradients = model.backward(X, y, initial_predictions)
    model.update_parameters(gradients, learning_rate=0.01)

    final_predictions = model.forward(X)
    final_loss = model.calculate_loss(y, final_predictions)

    assert np.isfinite(final_loss)
    assert final_loss != initial_loss

    print("Training step test passed!")


if __name__ == "__main__":
    test_model_architecture()
    test_forward_propagation()
    test_backward_propagation()
    test_training_step()

    print("\nAll model tests passed successfully.")
