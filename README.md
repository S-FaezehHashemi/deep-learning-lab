# Deep Learning Lab

A collection of practical Deep Learning projects developed as part of a Deep Learning course. This repository demonstrates the implementation, training, evaluation, and comparison of neural network models using Python and PyTorch.

## Projects

### Project 01 — MLP Function Approximation

Implementation of a Multi-Layer Perceptron (MLP) from scratch for nonlinear function approximation.

**Key topics:**
- Neural network implementation using NumPy
- Backpropagation algorithm
- Online and Full-Batch training methods
- Gradient Descent optimization
- Hyperparameter experiments and performance evaluation

### Project 02 — Deep MLP

Design and training of a Deep Multi-Layer Perceptron for nonlinear function approximation.

**Key topics:**
- Multi-hidden-layer neural network architecture
- Backpropagation and Full-Batch training
- Learning rate and hidden-layer size experiments
- Validation-based model selection
- Training performance and overfitting analysis

### Project 03 — Autoencoder and Denoising Autoencoder

Implementation and comparison of Autoencoder and Denoising Autoencoder models using the MNIST handwritten digit dataset.

**Key topics:**
- Deep Autoencoder architecture
- Image reconstruction
- Gaussian noise generation
- Denoising Autoencoder training
- Model evaluation using Mean Squared Error (MSE)

**Experimental results:**

| Model | Test MSE |
|---|---:|
| Autoencoder (clean inputs) | 0.009928 |
| Autoencoder (noisy inputs) | 0.047268 |
| Denoising Autoencoder (noisy inputs) | 0.012744 |

The Denoising Autoencoder achieved a **73.04% reduction in reconstruction error** compared with the standard Autoencoder on the same noisy test inputs.

## Technologies and Libraries

- Python
- NumPy
- PyTorch
- torchvision
- Matplotlib
- Pandas
- Scikit-learn
- Git and GitHub

## Repository Structure

```text
deep-learning-course-projects/
│
├── project-01-mlp-function-approximation/
│
├── project-02-deep-mlp/
│
├── project-03-autoencoder-mnist/
│   ├── src/
│   ├── results/
│   └── reports/
│
├── docs/
├── requirements.txt
├── config.py
├── .gitignore
└── README.md
```

Each project contains its implementation files, experimental results, and documentation.

## Installation

Clone the repository:

```bash
git clone https://github.com/S-FaezehHashemi/deep-learning-lab.git
cd deep-learning-lab
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Projects

Each project contains its own source code and execution scripts.

For example, to run the MNIST Autoencoder project, execute the relevant scripts from the repository root:

```bash
python project-03-autoencoder-mnist/src/train_ae.py
```

```bash
python project-03-autoencoder-mnist/src/train_dae.py
```

Refer to the individual project reports for detailed implementation and experimental results.

## Author

**Seyedeh Faezeh Hashemi**

Deep Learning Course Projects

---

*This repository is continuously developed as a practical learning portfolio in Deep Learning.*