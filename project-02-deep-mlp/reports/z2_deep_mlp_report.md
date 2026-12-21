# Deep Learning Project 02: Two-Hidden-Layer MLP for Z2 Function Approximation

## 1. Introduction

The objective of this project is to approximate a three-variable nonlinear function using a Multi-Layer Perceptron (MLP) with two hidden layers.

Two training algorithms are implemented and evaluated:

- Backpropagation (BP) with online weight updates.
- Fast Backpropagation (FBP) with batch gradient updates.

The experiments investigate training performance, learning rate selection, hidden-layer size, and overtraining behavior.

## 2. Target Function

The original target function is:

\[
Z_2(x,y,u)=
\left(1+x^{0.5(a+b)}+y^2+u^{1.5(a+b)}\right)^2
\]

The student-specific parameters are:

\[
a=1,\qquad b=2
\]

Therefore:

\[
Z_2(x,y,u)=
(1+x^{1.5}+y^2+u^{4.5})^2
\]

### Mathematical Assumption for Negative Inputs

The original expression contains fractional powers of \(x\) and \(u\), while both variables are defined over the interval \([-10,10]\). Ordinary real-valued fractional powers are not defined for negative inputs in this case.

To preserve the specified input domain and obtain a real-valued function, signed powers are used:

\[
sp(t,p)=\operatorname{sign}(t)|t|^p
\]

Thus, the function implemented in this project is:

\[
Z_2(x,y,u)=
\left(
1+sp(x,1.5)+y^2+sp(u,4.5)
\right)^2
\]

This is a computational assumption introduced to resolve the mathematical ambiguity. It is not claimed to be an explicitly specified interpretation by the instructor.

## 3. Dataset Preparation

A dataset containing 20,000 randomly generated samples was created.

| Parameter | Value |
|---|---:|
| Number of samples | 20,000 |
| Input features | 3 |
| Input range | [-10, 10] |
| Training samples | 14,000 |
| Validation samples | 3,000 |
| Test samples | 3,000 |
| Random seed | 42 |

The dataset was divided into training, validation, and testing subsets using a 70/15/15 split.

Input features were scaled by dividing them by 10. The target values were standardized using the mean and standard deviation of the training targets.

The original target mean was approximately 98,968,543.44, and its standard deviation was approximately 206,040,847.65.

## 4. Neural Network Architecture

The implemented MLP contains two hidden layers:

\[
3 \rightarrow 5 \rightarrow H \rightarrow 1
\]

Where:

- Input layer: 3 neurons.
- First hidden layer: exactly 5 neurons.
- Second hidden layer: variable number of neurons.
- Output layer: 1 neuron.

The hyperbolic tangent activation function (TanSig) is used in both hidden layers:

\[
f(x)=\tanh(x)
\]

The output layer uses a linear activation function.

Mean Squared Error (MSE) is used as the loss function.

Bias terms are enabled in all layers.

## 5. Training Algorithms

### 5.1. Backpropagation (BP)

The online BP algorithm updates the network parameters immediately after processing each training sample.

For every sample:

1. A forward pass is performed.
2. The prediction error is calculated.
3. Gradients are computed using backpropagation.
4. Network parameters are updated immediately.

Therefore, subsequent samples are processed using the updated parameters.

### 5.2. Fast Backpropagation (FBP)

The FBP implementation uses batch gradient updates.

For each epoch:

1. Predictions and gradients are calculated using the same current network parameters.
2. Gradients from all training samples are accumulated and averaged.
3. Network parameters are updated once using the averaged gradients.

This differs from online BP in the number and timing of parameter updates.

### 5.3. Best Model Restoration

During training, validation loss is monitored after each epoch.

The model parameters corresponding to the lowest validation loss are saved and restored after training. The final test loss is then calculated using the restored model.

This approach prevents the final model from being selected solely based on the last training epoch.

## 6. Experimental Results

### 6.1. FBP Learning Rate Experiment

The learning rate was investigated while keeping the network architecture fixed at 3-5-10-1.

The initial experiments showed that very small learning rates resulted in slow convergence, while excessively large learning rates could cause unstable training.

The refined experiment produced the following results:

| Learning Rate | Best Validation Loss | Best Epoch |
|---:|---:|---:|
| 0.07 | 0.03134101 | 1000 |
| 0.08 | 0.01987193 | 1000 |
| 0.09 | 0.01881219 | 908 |
| 0.10 | 0.04623501 | 632 |
| 0.11 | 0.06094856 | 1000 |
| 0.12 | 0.07130136 | 999 |
| 0.15 | 0.08108196 | 999 |

The best tested FBP learning rate was 0.09.

### 6.2. FBP Hidden Neuron Experiment

The number of neurons in the second hidden layer was investigated while keeping the first hidden layer fixed at five neurons.

The learning rate was set to 0.09, and the maximum number of epochs was 1000.

| Second Hidden Layer | Best Epoch | Validation Loss | Test Loss |
|---:|---:|---:|---:|
| 5 | 1000 | 0.01975672 | 0.01888242 |
| 10 | 908 | 0.01881219 | 0.01835726 |
| 15 | 1000 | 0.07306817 | 0.07190957 |
| 20 | 999 | 0.08191584 | 0.08123944 |
| 30 | 1000 | 0.03640267 | 0.03529347 |
| 40 | 1000 | 0.06746587 | 0.06774738 |

The best validation performance was obtained with 10 neurons in the second hidden layer.

Increasing the number of neurons did not necessarily improve performance.

### 6.3. FBP Overtraining Analysis

The overtraining experiment used the following configuration:

| Parameter | Value |
|---|---:|
| Architecture | 3-5-10-1 |
| Learning rate | 0.09 |
| Maximum epochs | 1000 |
| Training algorithm | FBP |

The best validation loss was obtained at epoch 908:

- Best training loss: 0.01668034
- Best validation loss: 0.01881219
- Test loss: 0.01835726

Training and validation losses generally decreased during training. After the best epoch, both losses showed deterioration.

This behavior indicates that continuing training beyond the best checkpoint was not beneficial. However, the observed pattern does not demonstrate the classic overfitting pattern of continuously decreasing training loss accompanied by increasing validation loss.

### 6.4. BP Learning Rate Experiment

The online BP learning rate was investigated using the 3-5-10-1 architecture.

The refined experiment produced the following results:

| Learning Rate | Best Validation Loss | Best Epoch | Test Loss |
|---:|---:|---:|---:|
| 0.005 | 0.00007778 | 97 | 0.00008222 |
| 0.0075 | 0.00005564 | 94 | 0.00005689 |
| 0.010 | 0.00003176 | 97 | 0.00003333 |
| 0.015 | 0.00013187 | 94 | 0.00013397 |
| 0.020 | 0.00009817 | 97 | 0.00010382 |

The best tested learning rate was 0.01.

Higher learning rates did not necessarily produce better results and sometimes resulted in less stable training.

### 6.5. BP Hidden Neuron Experiment

The number of neurons in the second hidden layer was investigated using a fixed learning rate of 0.01 and 100 training epochs.

| Second Hidden Layer | Best Epoch | Validation Loss | Test Loss |
|---:|---:|---:|---:|
| 5 | 94 | 0.00009220 | 0.00009502 |
| 10 | 97 | 0.00003176 | 0.00003333 |
| 15 | 97 | 0.00003899 | 0.00004369 |
| 20 | 97 | 0.00004202 | 0.00004674 |
| 30 | 97 | 0.00003045 | 0.00003450 |
| 40 | 97 | 0.00003489 | 0.00003943 |

The best validation performance was obtained with 30 neurons in the second hidden layer.

Although the 10-neuron configuration achieved a slightly lower test loss, model selection was based on validation loss rather than test loss.

### 6.6. BP Overtraining Analysis

The BP overtraining experiment used the following configuration:

| Parameter | Value |
|---|---:|
| Architecture | 3-5-30-1 |
| Learning rate | 0.01 |
| Maximum epochs | 300 |
| Training algorithm | Online BP |

The results were:

- Best epoch: 208
- Best validation loss: 0.00001621
- Test loss: 0.00001736

Training and validation losses exhibited fluctuations throughout the experiment. This is consistent with the online update mechanism, in which network parameters change after every training sample.

The best checkpoint was obtained at epoch 208. The close validation and test losses indicate good generalization on the evaluated test set.

The observed fluctuations alone are not sufficient evidence of classic overfitting.

## 7. BP and FBP Comparison

The best configurations found in the experiments are summarized below.

| Criterion | BP | FBP |
|---|---:|---:|
| Selected architecture | 3-5-30-1 | 3-5-10-1 |
| Selected learning rate | 0.01 | 0.09 |
| Best epoch in overtraining experiment | 208 | 908 |
| Best validation loss in overtraining experiment | 0.00001621 | 0.01881219 |
| Test loss in overtraining experiment | 0.00001736 | 0.01835726 |

Based on the experiments, BP achieved substantially lower validation and test losses than FBP.

However, this comparison should be interpreted carefully.

Online BP performs one parameter update per training sample, whereas FBP performs one batch update per epoch. Consequently, the number of parameter updates per epoch and the computational cost are different.

Furthermore, the selected hidden-layer sizes and learning rates were optimized separately for each method. Therefore, these results represent the best tested configurations rather than a comparison under an identical optimization budget.

## 8. Discussion

The experiments demonstrate several important observations:

1. Learning rate has a significant effect on convergence and training stability.
2. Increasing the number of neurons does not always improve approximation performance.
3. Validation loss is useful for selecting the best model checkpoint.
4. Online BP achieved lower errors than FBP in the tested configurations.
5. The training behavior of online BP can exhibit noticeable fluctuations because parameters are updated after every sample.
6. The number of parameter updates per epoch should be considered when comparing online and batch training methods.

One limitation is that the learning rate was tuned separately from the hidden-layer size. Interactions between these hyperparameters may affect the results.

## 9. Conclusion

A two-hidden-layer MLP was implemented to approximate the Z2 function using online BP and batch FBP.

Both algorithms were evaluated through learning-rate experiments, hidden-neuron experiments, and training-curve analysis.

The best observed BP overtraining configuration achieved a validation loss of 0.00001621 and a test loss of 0.00001736.

The best observed FBP overtraining configuration achieved a validation loss of 0.01881219 and a test loss of 0.01835726.

Under the tested configurations, BP provided more accurate approximations than FBP.

The experiments also highlighted the importance of validation-based model selection, appropriate learning-rate tuning, and careful interpretation of overtraining behavior.

## 10. Reproducibility

The experiments were implemented in Python using NumPy, Pandas, and Matplotlib.

The dataset generation and model initialization use a fixed random seed where configured.

Experiment scripts and generated result files are included in this repository.

The mathematical assumption used for negative fractional-power inputs is documented in Section 2 and should be considered when interpreting the results.