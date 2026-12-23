import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def load_mnist(batch_size=64, data_dir="project-03-autoencoder-mnist/data"):

    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST( root=data_dir, train=True, download=True,transform=transform)
    test_dataset = datasets.MNIST( root=data_dir, train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_loader = DataLoader( test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader


def show_samples(images, labels, num_samples=8):

    fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))

    for i in range(num_samples):
        image = images[i].squeeze(0)
        axes[i].imshow(image, cmap="gray")
        axes[i].set_title(f"Label: {labels[i].item()}")
        axes[i].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    train_loader, test_loader = load_mnist()
    images, labels = next(iter(train_loader))
    print("Training samples:", len(train_loader.dataset))
    print("Test samples:", len(test_loader.dataset))
    print("Batch image shape:", images.shape)
    print("Batch label shape:", labels.shape)
    print("Pixel minimum:", images.min().item())
    print("Pixel maximum:", images.max().item())
    print("Image dimensions:", images[0].squeeze(0).shape)

    show_samples(images, labels)
