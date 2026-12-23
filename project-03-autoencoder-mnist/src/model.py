
import torch
import torch.nn as nn


class Autoencoder(nn.Module):
    """
    Fully Connected Autoencoder for MNIST images.

    Architecture:
    784 -> 256 -> 64 -> 16 -> 64 -> 256 -> 784
    """

    def __init__(self):
        super(Autoencoder, self).__init__()

        # Encoder: compress کردن تصویر ورودی
        self.encoder = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 16)
        )

        # Decoder:بازسازی تصویر اصلی
        self.decoder = nn.Sequential(
            nn.Linear(16, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 784),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Flatten image: (batch_size, 1, 28, 28)
        # into (batch_size, 784)
        x = x.view(x.size(0), -1)

        # انکد و دیکود
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)

        # Restore ابعاد تصویر
        decoded = decoded.view(-1, 1, 28, 28)

        return decoded


if __name__ == "__main__":

    # ساخت مدل
    model = Autoencoder()

    # ساخت بچ از تصاویر
    sample_input = torch.rand(64, 1, 28, 28)

    # Forward
    output = model(sample_input)

    print("Input shape:", sample_input.shape)
    print("Output shape:", output.shape)
    print("Latent representation shape:",model.encoder(sample_input.view(64, -1)).shape)
    print("Output minimum:", output.min().item())
    print("Output maximum:", output.max().item())

    # تعداد پارامتر های قابل اموزش
    total_params = sum( p.numel() for p in model.parameters() if p.requires_grad)
    print("Trainable parameters:", total_params)
