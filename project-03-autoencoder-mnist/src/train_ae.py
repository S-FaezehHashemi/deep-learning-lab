
import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from data import load_mnist
from model import Autoencoder


def train_autoencoder(epochs=20,learning_rate=0.001,batch_size=64):
    # انتخاب دیوایس و سی پی یو
    device = torch.device( "cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # خروجی directory
    results_dir = "project-03-autoencoder-mnist/results"
    os.makedirs(results_dir, exist_ok=True)
    # Load MNIST
    train_loader, test_loader = load_mnist(batch_size=batch_size)

    # ساخت مدل
    model = Autoencoder().to(device)
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam( model.parameters(), lr=learning_rate)
    train_losses = []
    test_losses = []
    for epoch in range(epochs):

        # training 
        model.train()
        running_train_loss = 0.0

        for images, _ in train_loader:
            images = images.to(device)
            outputs = model(images)
            loss = criterion(outputs, images)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_train_loss += (loss.item() * images.size(0))

        epoch_train_loss = ( running_train_loss / len(train_loader.dataset))

        # مرحله evaluation
        model.eval()
        running_test_loss = 0.0

        with torch.no_grad():
            for images, _ in test_loader:
                images = images.to(device)

                outputs = model(images)
                loss = criterion(outputs, images)

                running_test_loss += (
                    loss.item() * images.size(0)
                )

        epoch_test_loss = ( running_test_loss / len(test_loader.dataset))
        train_losses.append(epoch_train_loss)
        test_losses.append(epoch_test_loss)
        print( f"Epoch [{epoch + 1}/{epochs}] " f"Train Loss: {epoch_train_loss:.6f} " f"Test Loss: {epoch_test_loss:.6f}")

    # ذخیره مدل اموزش دیده
    model_path = os.path.join( results_dir, "autoencoder.pth")
    torch.save(model.state_dict(), model_path)

    # ذخیره  CSV
    csv_path = os.path.join( results_dir, "ae_training_history.csv")
    with open(csv_path, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([ "epoch", "train_loss", "test_loss"])

        for epoch in range(epochs):
            writer.writerow([epoch + 1,train_losses[epoch],test_losses[epoch]])

    # منحنی loss
    plt.figure(figsize=(9, 5))
    plt.plot(range(1, epochs + 1),train_losses,label="Training Loss")
    plt.plot(range(1, epochs + 1),test_losses,label="Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Autoencoder Training and Test Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plot_path = os.path.join(results_dir, "ae_loss_curve.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print("\nTraining completed.")
    print("Model saved:", model_path)
    print("Training history saved:", csv_path)
    print("Loss curve saved:", plot_path)

    return model, train_losses, test_losses


if __name__ == "__main__":
    train_autoencoder()
