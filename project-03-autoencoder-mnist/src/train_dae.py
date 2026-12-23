
import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from data import load_mnist
from model import Autoencoder
from noise import add_gaussian_noise


def train_denoising_autoencoder(
    epochs=20,
    learning_rate=0.001,
    batch_size=64,
    sigma=0.3
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("Gaussian noise sigma:", sigma)

    results_dir = "project-03-autoencoder-mnist/results"
    os.makedirs(results_dir, exist_ok=True)

    train_loader, test_loader = load_mnist(batch_size=batch_size)

    model = Autoencoder().to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_losses = []
    test_losses = []

    # Create a fixed noisy test set for stable evaluation
    torch.manual_seed(42)

    test_images = torch.cat(
        [images for images, _ in test_loader],
        dim=0
    ).to(device)

    noisy_test_images = add_gaussian_noise(
        test_images,
        sigma=sigma
    )

    for epoch in range(epochs):

        # Training
        model.train()
        running_train_loss = 0.0

        for clean_images, _ in train_loader:

            clean_images = clean_images.to(device)

            noisy_images = add_gaussian_noise(
                clean_images,
                sigma=sigma
            )

            outputs = model(noisy_images)

            # Compare reconstructed images with clean images
            loss = criterion(outputs, clean_images)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * clean_images.size(0)

        epoch_train_loss = (
            running_train_loss / len(train_loader.dataset)
        )

        # Testing
        model.eval()
        running_test_loss = 0.0

        with torch.no_grad():
            for start in range(0, len(test_images), batch_size):

                clean_batch = test_images[start:start + batch_size]
                noisy_batch = noisy_test_images[start:start + batch_size]

                outputs = model(noisy_batch)

                loss = criterion(outputs, clean_batch)

                running_test_loss += (
                    loss.item() * clean_batch.size(0)
                )

        epoch_test_loss = running_test_loss / len(test_images)

        train_losses.append(epoch_train_loss)
        test_losses.append(epoch_test_loss)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {epoch_train_loss:.6f} "
            f"Test Loss: {epoch_test_loss:.6f}"
        )

    # Save trained model
    model_path = os.path.join(
        results_dir,
        "denoising_autoencoder.pth"
    )
    torch.save(model.state_dict(), model_path)

    # Save training history
    csv_path = os.path.join(
        results_dir,
        "dae_training_history.csv"
    )

    with open(csv_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "test_loss"])

        for epoch in range(epochs):
            writer.writerow([
                epoch + 1,
                train_losses[epoch],
                test_losses[epoch]
            ])

    # Plot loss curves
    plt.figure(figsize=(9, 5))

    plt.plot(
        range(1, epochs + 1),
        train_losses,
        label="Training Loss"
    )

    plt.plot(
        range(1, epochs + 1),
        test_losses,
        label="Test Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Denoising Autoencoder Training and Test Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plot_path = os.path.join(
        results_dir,
        "dae_loss_curve.png"
    )

    plt.savefig(plot_path, dpi=300)
    plt.close()

    print("\nTraining completed!")
    print("Model saved:", model_path)
    print("Training history saved:", csv_path)
    print("Loss curve saved:", plot_path)

    return model, train_losses, test_losses


if __name__ == "__main__":
    train_denoising_autoencoder()
