
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Project directories
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"


def get_mnist_loaders(batch_size=64):
    """
    Download MNIST if necessary and create training and test loaders.

    Images are converted to tensors with pixel values in [0, 1].
    """

    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(root=DATA_DIR,train=True,download=True,transform=transform,)
    test_dataset = datasets.MNIST(root=DATA_DIR,train=False,download=True,transform=transform,)
    train_loader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True,)
    test_loader = DataLoader( test_dataset, batch_size=batch_size, shuffle=False,)

    return train_loader, test_loader


def show_samples(images, labels, num_samples=8):
    """
    Display a few MNIST images with their labels.
    """

    fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))

    for i in range(num_samples):
        image = images[i].squeeze(0)

        axes[i].imshow(image, cmap="gray")
        axes[i].set_title(f"Label: {labels[i].item()}")
        axes[i].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    train_loader, test_loader = get_mnist_loaders()

    images, labels = next(iter(train_loader))

    print("MNIST dataset loaded successfully!")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Batch image shape: {images.shape}")
    print(f"Batch label shape: {labels.shape}")
    print(f"Pixel minimum: {images.min().item():.4f}")
    print(f"Pixel maximum: {images.max().item():.4f}")
    print(f"Image dimensions: {images.shape[-2:]}")

show_samples(images, labels)