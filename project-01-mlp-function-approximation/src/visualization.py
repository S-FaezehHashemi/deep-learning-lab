
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from data import generate_dataset, split_dataset


def plot_z1_surface(X_grid, Y_grid, Z_grid, save_dir):
    """Plot the 3D surface of the Z1 function."""

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    surface = ax.plot_surface(X_grid,Y_grid,Z_grid,cmap="viridis",edgecolor="none")

    ax.set_title("Z1 Function - 3D Surface")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z1(x, y)")

    fig.colorbar(surface, ax=ax, shrink=0.6, label="Z1 value")
    fig.tight_layout()

    fig.savefig(save_dir / "z1_surface.png", dpi=300)
    plt.show()
    plt.close(fig)


def plot_z1_contour(X_grid, Y_grid, Z_grid, save_dir):
    """Plot the contour map of the Z1 function."""

    fig, ax = plt.subplots(figsize=(9, 7))

    contour = ax.contourf(X_grid,Y_grid,Z_grid,levels=30,cmap="viridis")

    fig.colorbar(contour, ax=ax, label="Z1(x, y)")

    ax.set_title("Z1 Function - Contour Plot")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    fig.tight_layout()
    fig.savefig(save_dir / "z1_contour.png", dpi=300)
    plt.show()
    plt.close(fig)


def plot_train_test_distribution(
    X_train, X_test, save_dir
):
    """Visualize the distribution of training and testing inputs."""

    fig, ax = plt.subplots(figsize=(9, 7))

    ax.scatter(X_train[:, 0],X_train[:, 1],label="Training data",alpha=0.5,s=12)

    ax.scatter(X_test[:, 0],X_test[:, 1],label="Testing data",alpha=0.5,s=12)

    ax.set_title("Training and Testing Data Distribution")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(save_dir / "train_test_distribution.png", dpi=300)
    plt.show()
    plt.close(fig)


if __name__ == "__main__":

    # ساخت دایرکتوری خروجی
    project_dir = Path(__file__).resolve().parents[1]
    results_dir = project_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # تولید دیتاست
    X, y = generate_dataset(n_points=100)

    # تقسیم دیتاست به مجموعه های اموزش و تست
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    # بازسازی شبکه برای تصویرسازی
    x_values = np.linspace(-10, 10, 100)
    y_values = np.linspace(-10, 10, 100)

    X_grid, Y_grid = np.meshgrid(x_values, y_values)
    Z_grid = y.reshape(100, 100)

    # نمودار ها
    plot_z1_surface(X_grid, Y_grid, Z_grid, results_dir)

    plot_z1_contour(X_grid, Y_grid, Z_grid, results_dir)

    plot_train_test_distribution(
        X_train,
        X_test,
        results_dir
    )

    print("All visualizations generated successfully!")
    print("Results saved in:", results_dir)
