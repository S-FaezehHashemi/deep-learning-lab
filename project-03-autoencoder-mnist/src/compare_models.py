import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import csv
from data import load_mnist
from model import Autoencoder
from noise import add_gaussian_noise

def load_model(model_path, device):
    model = Autoencoder().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def compare_models(sigma=0.3):
    device = torch.device( "cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader = load_mnist()
    ae = load_model("project-03-autoencoder-mnist/results/autoencoder.pth",device)
    dae = load_model( "project-03-autoencoder-mnist/results/denoising_autoencoder.pth", device)
    torch.manual_seed(42)
    criterion = nn.MSELoss(reduction="sum")
    ae_noisy_error = 0.0
    dae_error = 0.0
    ae_clean_error = 0.0
    total_pixels = 0

    first_images = None

    with torch.no_grad():
        for clean_images, _ in test_loader:
            clean_images = clean_images.to(device)

            noisy_images = add_gaussian_noise(clean_images,sigma=sigma)
            ae_clean_output = ae(clean_images)
            ae_noisy_output = ae(noisy_images)
            dae_output = dae(noisy_images)
            ae_clean_error += criterion(ae_clean_output, clean_images).item()
            ae_noisy_error += criterion(ae_noisy_output, clean_images).item()
            dae_error += criterion( dae_output, clean_images).item()
            total_pixels += clean_images.numel()
            if first_images is None:
                first_images = (
                    clean_images[:8].cpu(),
                    noisy_images[:8].cpu(),
                    ae_noisy_output[:8].cpu(),
                    dae_output[:8].cpu()
                )

    ae_clean_mse = ae_clean_error / total_pixels
    ae_noisy_mse = ae_noisy_error / total_pixels
    dae_mse = dae_error / total_pixels
    print("\n--- Model Comparison ---")
    print(f"AE on clean images MSE: {ae_clean_mse:.6f}")
    print(f"AE on noisy images MSE: {ae_noisy_mse:.6f}")
    print(f"DAE on noisy images MSE: {dae_mse:.6f}")
    improvement = ( (ae_noisy_mse - dae_mse) / ae_noisy_mse) * 100
    metrics_path = ("project-03-autoencoder-mnist/results/""ae_dae_comparison_metrics.csv")
    with open(metrics_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Model", "Evaluation Input", "MSE"])
        writer.writerow([ "Autoencoder", "Clean images", ae_clean_mse])
        writer.writerow([ "Autoencoder", "Noisy images", ae_noisy_mse])
        writer.writerow([ "Denoising Autoencoder", "Noisy images", dae_mse])

    print("Comparison metrics saved to:", metrics_path)
    print(f"DAE improvement over AE on noisy inputs: {improvement:.2f}%")
    titles = ["Original","Noisy Input","AE Output","DAE Output"]
    fig, axes = plt.subplots(4, 8, figsize=(14, 8))
    for row in range(4):
        for col in range(8):
            axes[row, col].imshow(
                first_images[row][col].squeeze(),
                cmap="gray"
            )
            axes[row, col].axis("off")

            if col == 0:
                axes[row, col].set_ylabel(
                    titles[row],
                    fontsize=11
                )

    plt.tight_layout()
    output_path = ("project-03-autoencoder-mnist/results/""ae_dae_comparison.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print("\nComparison image saved to:", output_path)

    plt.show()


if __name__ == "__main__":
    compare_models()
