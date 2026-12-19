
import numpy as np
from model import MLP


# Generate simple sample data
X = np.array([
    [-1.0, -1.0],
    [-1.0,  1.0],
    [ 1.0, -1.0],
    [ 1.0,  1.0],
    [ 0.0,  0.0],
    [ 0.5,  0.5],
    [-0.5,  0.5],
    [ 0.5, -0.5]
])

# A simple target function for testing
y = (X[:, 0] ** 2 + X[:, 1] ** 2).reshape(-1, 1)

# Create model
model = MLP(
    input_size=2,
    hidden_size=10,
    output_size=1,
    learning_rate=0.01,
    use_bias=True,
    random_seed=42
)

# Initial prediction and loss
initial_predictions = model.forward(X)
initial_loss = model.calculate_loss(y, initial_predictions)

# Train model
loss_history = model.train(X, y, epochs=1000)

# Final prediction and loss
final_predictions = model.forward(X)
final_loss = model.calculate_loss(y, final_predictions)

print("Initial MSE:", initial_loss)
print("Final MSE:", final_loss)

print("\nFirst 5 loss values:", loss_history[:5])
print("Last 5 loss values:", loss_history[-5:])

# Tests
assert np.isfinite(final_loss)
assert final_loss < initial_loss

print("\nAll tests passed successfully!")
