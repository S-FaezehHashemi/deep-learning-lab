import os
import torch
import matplotlib.pyplot as plt
from data import load_mnist
from model import Autoencoder
from noise import add_gaussian_noise


def evaluate_dae(sigma=0.3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader = load_mnist()
    model = Autoencoder().to(device)
    model_path = ("project-03-autoencoder-mnist/results/""denoising_autoencoder.pth")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    torch.manual_seed(42)
    clean_images, labels = next(iter(test_loader))
    clean_images = clean_images.to(device)
    noisy_images = add_gaussian_noise( clean_images, sigma=sigma)
    with torch.no_grad():
        reconstructed_images = model(noisy_images)

    fig, axes = plt.subplots(3, 8, figsize=(14, 6))
    for i in range(8):
        axes[0, i].imshow( clean_images[i].cpu().squeeze(), cmap="gray")
        axes[0, i].set_title(f"Original: {labels[i].item()}")
        axes[0, i].axis("off")
        axes[1, i].imshow( noisy_images[i].cpu().squeeze(), cmap="gray")
        axes[1, i].set_title("Noisy")
        axes[1, i].axis("off")
        axes[2, i].imshow( reconstructed_images[i].cpu().squeeze(), cmap="gray")
        axes[2, i].set_title("Denoised")
        axes[2, i].axis("off")

    plt.tight_layout()

    output_path = ("project-03-autoencoder-mnist/results/""dae_reconstructions.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print("Reconstruction image saved to:", output_path)
    plt.show()


if __name__ == "__main__":
    evaluate_dae()
