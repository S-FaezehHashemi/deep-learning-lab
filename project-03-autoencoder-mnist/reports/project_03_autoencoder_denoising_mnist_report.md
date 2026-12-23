# Project 03: Autoencoder and Denoising Autoencoder on MNIST

## 1. Introduction

The objective of this project is to design, implement, and evaluate deep neural network architectures for image reconstruction and noise removal using the MNIST handwritten digit dataset.

Two models are implemented:

- **Autoencoder (AE):** Learns to reconstruct clean input images.
- **Denoising Autoencoder (DAE):** Learns to reconstruct clean images from noisy inputs.

The performance of both models is evaluated using Mean Squared Error (MSE) and visual comparisons.

## 2. Dataset Description

The MNIST dataset consists of grayscale images of handwritten digits.

- Training samples: 60,000
- Test samples: 10,000
- Image dimensions: 28 × 28 pixels
- Number of channels: 1
- Pixel value range: [0, 1]

Each image is flattened into a 784-dimensional vector before being processed by the fully connected network.

## 3. Deep Neural Network Architecture

A symmetric fully connected architecture is used for both models.

**Network architecture:**

784 → 256 → 64 → 16 → 64 → 256 → 784

The architecture consists of:

**Encoder:**
- Input layer: 784 neurons
- Hidden layer: 256 neurons, ReLU
- Hidden layer: 64 neurons, ReLU
- Latent representation: 16 neurons

**Decoder:**
- Hidden layer: 64 neurons, ReLU
- Hidden layer: 256 neurons, ReLU
- Output layer: 784 neurons, Sigmoid

The output is reshaped into a 28 × 28 grayscale image.

The same architecture is used for both AE and DAE to support a consistent comparison.

## 4. Autoencoder Implementation

The Autoencoder is trained to reconstruct its original input.

The input and target images are identical and contain no artificially added noise.

The reconstruction error is calculated using Mean Squared Error (MSE).

The trained model is saved as:

`results/autoencoder.pth`

Training history and reconstruction visualizations are also saved in the results directory.

## 5. Denoising Autoencoder Implementation

The Denoising Autoencoder receives noisy images and learns to reconstruct their corresponding clean versions.

Gaussian noise is generated using:

`noise = torch.randn_like(images) * sigma`

The noisy image is calculated as:

`noisy_images = images + noise`

Pixel values are then clipped to the range [0, 1].

The selected noise standard deviation is:

**sigma = 0.3**

During training:
- Input: Noisy MNIST images
- Target: Original clean MNIST images
- Loss: MSE

The trained model is saved as:

`results/denoising_autoencoder.pth`

## 6. Training Configuration

Both models use the following training configuration:

| Parameter | Value |
|---|---:|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 64 |
| Number of epochs | 20 |
| Loss function | MSELoss |
| Activation (hidden layers) | ReLU |
| Output activation | Sigmoid |
| Noise standard deviation (DAE) | 0.3 |
| Device | CPU |

## 7. Experimental Results

### 7.1 Autoencoder Results

The Autoencoder successfully learns to reconstruct clean MNIST images.

Final test reconstruction loss:

**MSE = 0.009928**

The reconstructed images preserve the general structure of the original handwritten digits, although some details become slightly blurred due to the compressed latent representation.

### 7.2 Denoising Autoencoder Results

The Denoising Autoencoder learns to remove Gaussian noise while preserving the main structures of handwritten digits.

Final test reconstruction loss:

**MSE = 0.012744**

The visual results demonstrate that the model can reconstruct recognizable digits from noisy inputs.

## 8. Comparison Between AE and DAE

To evaluate denoising performance, both models are tested using the same noisy test inputs and compared against the corresponding clean images.

| Model | Evaluation Input | Test MSE |
|---|---|---:|
| Autoencoder | Clean images | 0.009928 |
| Autoencoder | Noisy images | 0.047268 |
| Denoising Autoencoder | Noisy images | 0.012744 |

The relative improvement of DAE over AE on noisy inputs is calculated as:

Improvement = ((MSE_AE - MSE_DAE) / MSE_AE) × 100

**DAE achieves a 73.04% reduction in reconstruction error compared with AE on noisy inputs.**

This result demonstrates the advantage of training an Autoencoder specifically for denoising tasks.

Note that the clean-input AE result is a reference value and is not directly comparable to the noisy-input results.

## 9. Visualizations

The following experimental outputs are included in the results directory:

- `ae_loss_curve.png`: Autoencoder training and test loss.
- `ae_reconstructions.png`: Original and reconstructed images.
- `noisy_samples.png`: Original and Gaussian-noisy images.
- `dae_loss_curve.png`: Denoising Autoencoder training and test loss.
- `dae_reconstructions.png`: Original, noisy, and denoised images.
- `ae_dae_comparison.png`: Visual comparison of AE and DAE outputs.
- `ae_dae_comparison_metrics.csv`: Numerical comparison results.

## 10. Conclusion

In this project, a deep Autoencoder and a Denoising Autoencoder were successfully implemented and trained using the MNIST dataset.

The Autoencoder learned to reconstruct clean handwritten digit images. The Denoising Autoencoder learned to recover clean images from inputs corrupted by Gaussian noise.

The experimental results show that DAE significantly outperforms the conventional AE when processing noisy images, achieving a 73.04% reduction in reconstruction MSE.

This project demonstrates the effectiveness of deep Autoencoders for image reconstruction and noise reduction.

## 11. Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- CSV

## 12. Project Structure

```text
project-03-autoencoder-mnist/
├── src/
│   ├── data.py
│   ├── model.py
│   ├── noise.py
│   ├── train_ae.py
│   ├── train_dae.py
│   ├── evaluate_ae.py
│   ├── evaluate_dae.py
│   └── compare_models.py
├── results/
│   ├── autoencoder.pth
│   ├── denoising_autoencoder.pth
│   ├── ae_training_history.csv
│   ├── dae_training_history.csv
│   ├── ae_loss_curve.png
│   ├── dae_loss_curve.png
│   ├── ae_reconstructions.png
│   ├── noisy_samples.png
│   ├── dae_reconstructions.png
│   ├── ae_dae_comparison.png
│   └── ae_dae_comparison_metrics.csv
└── reports/
    └── project_03_report.md
```