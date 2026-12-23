import torch
import matplotlib.pyplot as plt
from data import load_mnist


def add_gaussian_noise(images, sigma=0.3):
    noise = torch.randn_like(images) * sigma
    noisy_images = images + noise
    noisy_images = torch.clamp(noisy_images, min=0.0, max=1.0)
    return noisy_images


if __name__ == "__main__":
    _, test_loader = load_mnist()
    images, labels = next(iter(test_loader))
    noisy_images = add_gaussian_noise(images, sigma=0.3)
    fig, axes = plt.subplots(2, 8, figsize=(14, 4))
    for i in range(8):
        axes[0, i].imshow(images[i].squeeze(), cmap="gray")
        axes[0, i].set_title(f"Original: {labels[i].item()}")
        axes[0, i].axis("off")
        axes[1, i].imshow(noisy_images[i].squeeze(), cmap="gray")
        axes[1, i].set_title("Noisy")
        axes[1, i].axis("off")
    plt.tight_layout()
    output_path = "project-03-autoencoder-mnist/results/noisy_samples.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print("Noisy samples saved to:", output_path)
    plt.show()
