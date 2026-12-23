import os
import torch
import matplotlib.pyplot as plt
from data import load_mnist
from model import Autoencoder


def evaluate_autoencoder():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # لود کردن دیتاست تست
    _, test_loader = load_mnist(batch_size=64)

    # لود مدل  train شده
    model = Autoencoder().to(device)
    model_path = ( "project-03-autoencoder-mnist/results/autoencoder.pth")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # گرفتن مجموعه تصاویر تست
    images, labels = next(iter(test_loader))
    images = images.to(device)

    # بازسازی تصاویر
    with torch.no_grad():
        reconstructed = model(images)

    # نمایش تصاویر اصلی و بازسازی شده
    num_images = 8

    fig, axes = plt.subplots(2, num_images, figsize=(15, 5))
    for i in range(num_images):

        # تصویر اصلی
        axes[0, i].imshow( images[i].cpu().squeeze(),cmap="gray")
        axes[0, i].set_title(f"Original: {labels[i].item()}")
        axes[0, i].axis("off")

        # تصویر بازسازی شده
        axes[1, i].imshow( reconstructed[i].cpu().squeeze(), cmap="gray")
        axes[1, i].set_title("Reconstructed")
        axes[1, i].axis("off")

    plt.tight_layout()

    # سیو فیگر ها
    os.makedirs( "project-03-autoencoder-mnist/results", exist_ok=True)
    plt.savefig("project-03-autoencoder-mnist/results/ae_reconstructions.png", dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    evaluate_autoencoder()
