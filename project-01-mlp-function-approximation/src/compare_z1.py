
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from functions import z1_function
from model import MLP

# 1. Generate a grid over the input domain
x_values = np.linspace(-10, 10, 100)
y_values = np.linspace(-10, 10, 100)

X_grid, Y_grid = np.meshgrid(x_values, y_values)

# 2. Calculate the true Z1 function
Z_true = z1_function(X_grid, Y_grid, a=1, b=2)

# 3. Prepare normalized inputs for the MLP
X_input = np.column_stack((
    X_grid.ravel() / 10.0,
    Y_grid.ravel() / 10.0
))

# 4. Create and train the MLP
model = MLP(
    input_size=2,
    hidden_size=10,
    output_size=1,
    learning_rate=0.01,
    use_bias=True,
    random_seed=42
)

print("Training started...")
model.train(X_input, Z_true.reshape(-1, 1), epochs=10000)
print("Training completed!")

# 5. Predict the output
Z_predicted = model.forward(X_input).reshape(100, 100)

# 6. Calculate absolute error
Z_error = np.abs(Z_true - Z_predicted)

mse = np.mean((Z_true - Z_predicted) ** 2)
print(f"\nFull-grid MSE: {mse:.8f}")

# 7. Plot comparison
fig = plt.figure(figsize=(18, 5))

ax1 = fig.add_subplot(131, projection="3d")
ax1.plot_surface(X_grid, Y_grid, Z_true, cmap="viridis")
ax1.set_title("True Z1 Function")
ax1.set_xlabel("X")
ax1.set_ylabel("Y")
ax1.set_zlabel("Z")

ax2 = fig.add_subplot(132, projection="3d")
ax2.plot_surface(X_grid, Y_grid, Z_predicted, cmap="viridis")
ax2.set_title("MLP Predicted Z1")
ax2.set_xlabel("X")
ax2.set_ylabel("Y")
ax2.set_zlabel("Z")

ax3 = fig.add_subplot(133)
contour = ax3.contourf(
    X_grid, Y_grid, Z_error,
    levels=30,
    cmap="inferno"
)
fig.colorbar(contour, ax=ax3, label="Absolute Error")
ax3.set_title("Absolute Prediction Error")
ax3.set_xlabel("X")
ax3.set_ylabel("Y")

plt.tight_layout()

# 8. Save results
project_dir = Path(__file__).resolve().parents[1]
results_dir = project_dir / "results"
results_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    results_dir / "z1_prediction_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("\nComparison plot saved successfully!")
