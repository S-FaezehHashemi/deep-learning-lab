# Z1 Function Approximation Using Multi-Layer Perceptron

**Course:** Deep Learning

**Project:** Single Hidden-Layer MLP Function Approximation

**Student Parameters:** a = 1, b = 2

---

## 1. Introduction

The objective of this project is to approximate a two-dimensional mathematical function using a Multi-Layer Perceptron (MLP) neural network.

The network is implemented from scratch using Python and NumPy. Its parameters are optimized using gradient-based learning algorithms.

The main objectives of this experiment are:

- To implement an MLP with one hidden layer.
- To investigate the effect of bias terms on network performance.
- To study the effect of the number of hidden neurons.
- To analyze the influence of the learning rate.
- To determine a suitable number of training epochs.
- To investigate possible overtraining.
- To compare Backpropagation (BP) and Full Batch Backpropagation (FBP).

## 2. Mathematical Definition of the Target Function

The target function is defined as:

\[
Z_1(x,y)=
\frac{\sin(0.1(a+b)x)}{0.1(a+b)x}
\cdot
\frac{\sin(0.1(a+b)y)}{0.1(a+b)y}
\]

The student-specific parameters are:

\[
a=1,\qquad b=2
\]

Therefore:

\[
a+b=3
\]

The resulting function is:

\[
Z_1(x,y)=
\frac{\sin(0.3x)}{0.3x}
\cdot
\frac{\sin(0.3y)}{0.3y}
\]

The input variables are defined over the following ranges:

\[
-10\leq x\leq 10
\]

\[
-10\leq y\leq 10
\]

At zero, the corresponding sinc term is defined using its limit:

\[
\lim_{t\to 0}\frac{\sin(t)}{t}=1
\]

Thus, the function is well-defined when either input variable is zero.

## 3. Dataset Generation and Preprocessing

A two-dimensional grid was generated using 100 equally spaced values for each input variable.

Consequently, the dataset contains:

\[
100\times100=10,000
\]

input samples.

Each input sample consists of two features:

\[
X=[x,y]
\]

The corresponding target value is calculated using the Z1 function.

### 3.1 Input Normalization

The input features were divided by 10:

\[
x_{\text{normalized}}=\frac{x}{10}
\]

\[
y_{\text{normalized}}=\frac{y}{10}
\]

This transforms both input variables into the interval [-1, 1].

### 3.2 Dataset Splitting

For the main comparative experiments, the dataset was divided into three subsets:

- Training set: 70%
- Validation set: 15%
- Test set: 15%

A fixed random state of 42 was used to ensure reproducibility.

The validation set was used for model selection and hyperparameter evaluation, while the test set was reserved for final performance evaluation.

---

## 4. MLP Architecture

A Multi-Layer Perceptron (MLP) with one hidden layer was implemented from scratch using Python and NumPy.

The network architecture consists of:

- Input layer: 2 neurons corresponding to the input variables \(x\) and \(y\).
- Hidden layer: A variable number of neurons with TanSig activation.
- Output layer: 1 neuron with a linear activation function.

The general architecture can be represented as:

\[
2 \rightarrow H \rightarrow 1
\]

where \(H\) denotes the number of hidden neurons.

The number of hidden neurons was varied during the experiments to investigate its influence on approximation accuracy.

### 4.1 Forward Propagation

The input matrix is denoted by \(X\).

The hidden-layer weighted input is calculated as:

\[
Z^{(1)}=XW^{(1)}+b^{(1)}
\]

The hidden-layer activation is:

\[
A^{(1)}=\operatorname{TanSig}(Z^{(1)})
\]

The output layer uses a linear activation function:

\[
\hat{Y}=A^{(1)}W^{(2)}+b^{(2)}
\]

where:

- \(W^{(1)}\) and \(W^{(2)}\) are weight matrices.
- \(b^{(1)}\) and \(b^{(2)}\) are bias vectors.
- \(\hat{Y}\) represents the predicted output.

When bias is disabled, the bias terms are omitted from both layers.

### 4.2 TanSig Activation Function

The hyperbolic tangent activation function, also known as TanSig, is used in the hidden layer.

It is defined as:

\[
f(z)=\tanh(z)
\]

Its output range is:

\[
-1 < f(z) < 1
\]

The derivative of the function is:

\[
f'(z)=1-\tanh^2(z)
\]

This derivative is used during backpropagation to calculate the gradients of the hidden-layer parameters.

### 4.3 Output Activation Function

A linear activation function is used in the output layer:

\[
f(z)=z
\]

This choice is appropriate because the target function produces continuous real-valued outputs rather than class labels.

### 4.4 Loss Function

The Mean Squared Error (MSE) is used to measure the difference between predicted and actual outputs:

\[
MSE=\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat{y}_i)^2
\]

where:

- \(N\) is the number of samples.
- \(y_i\) is the actual target value.
- \(\hat{y}_i\) is the predicted value.

A lower MSE indicates better approximation performance.

### 4.5 Weight Initialization

The network weights are initialized using a fan-in scaled normal distribution.

For the first layer:

\[
W^{(1)}\sim
\mathcal{N}\left(0,\frac{1}{n_{\text{in}}}\right)
\]

For the second layer:

\[
W^{(2)}\sim
\mathcal{N}\left(0,\frac{1}{n_{\text{hidden}}}\right)
\]

The bias vectors are initialized to zero.

A fixed random seed of 42 is used to make the initialization reproducible.

---

## 5. Training Algorithms: BP and FBP

The network parameters are optimized using gradient descent and backpropagation.

Two training strategies are investigated: online Backpropagation (BP) and Full Batch Backpropagation (FBP).

### 5.1 Backpropagation (BP)

In the online BP approach, the network processes one training sample at a time.

For each sample:

1. Forward propagation is performed.
2. The prediction error is calculated.
3. Gradients are computed using backpropagation.
4. Network weights and biases are updated immediately.

The parameter update rule is:

\[
W\leftarrow W-\eta\nabla_W L_i
\]

where:

- \(\eta\) is the learning rate.
- \(L_i\) is the loss associated with the current sample.

Therefore, the network parameters are updated once for each training sample.

The training samples are shuffled at the beginning of each epoch to reduce dependence on their ordering.

### 5.2 Full Batch Backpropagation (FBP)

In FBP, the network processes all training samples before updating its parameters.

The average gradient over the complete training set is calculated:

\[
\nabla_W L=
\frac{1}{N}
\sum_{i=1}^{N}\nabla_W L_i
\]

The parameters are then updated using:

\[
W\leftarrow W-\eta\nabla_W L
\]

Unlike online BP, only one parameter update is performed per epoch.

### 5.3 Main Difference Between BP and FBP

The main difference is the number of parameter updates.

For a training set containing 7,000 samples:

- BP performs 7,000 parameter updates per epoch.
- FBP performs one parameter update per epoch.

Therefore, the same number of epochs does not represent the same number of parameter updates or the same computational budget.

Learning rates were selected separately for the two methods to obtain effective training configurations.

### 5.4 Training and Validation Monitoring

Training and validation MSE are calculated after each epoch.

The validation loss is monitored to evaluate generalization performance and identify the epoch with the lowest validation error.

The epoch corresponding to the minimum validation MSE is considered the best epoch among the evaluated epochs.

The test dataset is reserved for final evaluation and is not used to select hyperparameters.

## 6. Experimental Results and Analysis

This section presents the experimental results obtained from training the MLP using BP and FBP. The effects of bias terms, hidden-layer size, learning rate, and training epochs are investigated.

### 6.1. Effect of Bias Terms

The first experiment investigates the influence of bias terms on the approximation performance.

Two networks with identical configurations were trained, with the only difference being the use of bias terms.

#### BP Results

The BP experiment used 50 hidden neurons, a learning rate of 0.015, and 3,000 epochs.

| Metric | With Bias | Without Bias |
|---|---:|---:|
| Best Epoch | 2945 | 34 |
| Best Validation MSE | 0.00000137 | 0.20919895 |
| Training MSE | 0.00000153 | 0.22053064 |
| Validation MSE | 0.00000155 | 0.20926473 |
| Test MSE | 0.00000161 | 0.22162954 |

The results demonstrate a substantial performance difference between the two configurations.

The network with bias achieved a significantly lower validation error. This indicates that bias terms are important for the approximation of the target function under the selected network configuration.

#### FBP Results

The FBP bias experiment used 20 hidden neurons, a learning rate of 0.2, and 40,000 epochs.

| Configuration | Best Validation MSE |
|---|---:|
| With Bias | 0.00007512 |
| Without Bias | 0.20928242 |

Similar to BP, the FBP results show that including bias terms substantially improves approximation performance.

Overall, both training methods benefit significantly from the inclusion of bias terms.

**Figure references:**

- `results/bias_comparison_bp.png`
- `results/bias_comparison.png`

### 6.2. Effect of the Number of Hidden Neurons

The number of hidden neurons was varied to investigate the effect of network capacity on approximation accuracy.

Five configurations were evaluated: 5, 10, 20, 30, and 50 hidden neurons.

#### BP Results

The BP experiment used a learning rate of 0.001 and 1,000 epochs.

| Hidden Neurons | Best Validation MSE |
|---:|---:|
| 5 | 0.00013531 |
| 10 | 0.00007581 |
| 20 | 0.00007716 |
| 30 | 0.00007861 |
| 50 | 0.00006543 |

Among the tested configurations, 50 hidden neurons achieved the lowest validation MSE.

#### FBP Results

The FBP experiment used a learning rate of 0.2 and 40,000 epochs.

| Hidden Neurons | Best Validation MSE |
|---:|---:|
| 5 | 0.00012143 |
| 10 | 0.00007042 |
| 20 | 0.00007512 |
| 30 | 0.00007216 |
| 50 | 0.00006073 |

The lowest validation error was also obtained with 50 hidden neurons.

These experiments suggest that increasing the hidden-layer size improved approximation performance within the tested configurations.

However, the results do not establish that 50 is the globally optimal number of neurons. In addition, the BP and FBP experiments used different learning rates and epoch counts, so their numerical results should not be interpreted as a controlled comparison of the two training algorithms.

**Figure references:**

- `results/hidden_neurons_bp_experiment.png`
- `results/hidden_neurons_fbp_experiment.png`

### 6.3. Effect of the Learning Rate

The learning rate controls the magnitude of parameter updates during gradient-based optimization.

Different learning rates were evaluated to identify configurations with lower validation error.

#### BP Results

The initial experiment evaluated learning rates from 0.0001 to 0.005. A second experiment examined higher values.

The best results from the second experiment are summarized below.

| Learning Rate | Best Epoch | Best Validation MSE |
|---:|---:|---:|
| 0.003 | 1995 | 0.00001838 |
| 0.005 | 1993 | 0.00001269 |
| 0.0075 | 1993 | 0.00000887 |
| 0.01 | 1993 | 0.00000668 |
| 0.015 | 1997 | 0.00000377 |

Among the tested learning rates, 0.015 achieved the lowest validation error.

Therefore, 0.015 was selected as the learning rate for the subsequent BP optimal-epoch and bias experiments.

#### FBP Results

The FBP learning-rate experiments initially evaluated values between 0.001 and 0.1. A finer search was subsequently performed.

The finer experiment produced the following results:

| Learning Rate | Validation MSE |
|---:|---:|
| 0.05 | 0.00019911 |
| 0.075 | 0.00018361 |
| 0.1 | 0.00017061 |
| 0.125 | 0.00015911 |
| 0.15 | 0.00014867 |
| 0.2 | 0.00013043 |

The learning rate of 0.2 achieved the lowest validation error among the tested values.

Consequently, 0.2 was selected for the subsequent FBP experiments.

These values represent the best configurations within the tested ranges and do not necessarily correspond to globally optimal learning rates.

**Figure references:**

- `results/learning_rate_bp_experiment.png`
- `results/learning_rate_fine_experiment.png`

### 6.4. Optimal Epoch and Overtraining Analysis

The number of training epochs affects how well the network learns the target function.

Training and validation losses were monitored to identify the epoch associated with the minimum validation error.

#### BP Results

The BP experiment used:

- Hidden neurons: 50
- Learning rate: 0.015
- Maximum epochs: 3,000

The minimum validation error was obtained at epoch 2945.

| Metric | MSE |
|---|---:|
| Training MSE | 0.00000153 |
| Validation MSE | 0.00000155 |
| Test MSE | 0.00000161 |

The training, validation, and test errors are very close to one another.

This suggests that the trained network generalizes well to the held-out test samples.

The small difference between training and validation errors does not indicate substantial overtraining at the final epoch.

#### FBP Results

The FBP experiment used:

- Hidden neurons: 20
- Learning rate: 0.2
- Maximum epochs: 40,000

The minimum validation error was obtained at epoch 40,000.

| Metric | MSE |
|---|---:|
| Training MSE | 0.00007875 |
| Validation MSE | 0.00007512 |
| Test MSE | 0.00008049 |

The validation loss continued to decrease throughout the tested training range.

The improvement during the final 1,000 epochs was small, indicating that the learning curve was approaching a plateau.

However, because the minimum validation error occurred at the final tested epoch, the experiment does not establish a definitive optimal epoch beyond the evaluated range.

#### Overtraining Discussion

Overtraining occurs when the network continues to fit the training data while its performance on unseen data deteriorates.

In these experiments, the final training and validation errors remained close for both BP and FBP.

No substantial overtraining was observed in the reported final configurations.

**Figure references:**

- `results/bp_optimal_epoch.png`
- `results/z1_optimal_epoch.png`
- `results/train_test_loss.png`

### 6.5. BP and FBP Comparison

BP and FBP use the same backpropagation principle but differ in how gradients are accumulated and how frequently parameters are updated.

For the selected configurations, the final results are:

| Metric | BP | FBP |
|---|---:|---:|
| Hidden Neurons | 50 | 20 |
| Learning Rate | 0.015 | 0.2 |
| Training Epochs | 3,000 | 40,000 |
| Training MSE | 0.00000153 | 0.00007875 |
| Validation MSE | 0.00000155 | 0.00007512 |
| Test MSE | 0.00000161 | 0.00008049 |

The BP configuration achieved lower training, validation, and test errors in these experiments.

However, this comparison is based on separately selected configurations with different hidden-layer sizes, learning rates, and epoch counts.

Furthermore, BP performs one update per training sample, whereas FBP performs one update per epoch. Therefore, equal epoch counts would not represent equal numbers of parameter updates.

The results demonstrate that both methods can approximate the target function successfully under suitable configurations. A definitive conclusion about the inherent superiority of either method would require a controlled comparison under equivalent computational budgets.

## 7. Conclusion

In this project, a Multi-Layer Perceptron (MLP) neural network was implemented from scratch using Python and NumPy to approximate the two-dimensional Z1 mathematical function.

The network consisted of two input neurons, one hidden layer with TanSig activation, and one linear output neuron.

Several experiments were conducted to investigate the effects of different network configurations and training parameters.

The main findings are summarized below:

1. **Effect of Bias:** Including bias terms significantly improved approximation accuracy in both BP and FBP experiments. Networks without bias produced substantially higher validation errors.

2. **Number of Hidden Neurons:** Among the tested configurations (5, 10, 20, 30, and 50 neurons), 50 hidden neurons achieved the lowest validation error for both BP and FBP under their respective experimental settings.

3. **Learning Rate:** The best tested learning rates were 0.015 for BP and 0.2 for FBP. These values were selected based on validation performance within the investigated ranges.

4. **Optimal Epoch:** For BP, the minimum validation error was obtained at epoch 2945. For FBP, the minimum validation error occurred at the final evaluated epoch of 40,000. Therefore, the FBP experiment did not establish a definitive optimum beyond this training range.

5. **Generalization Performance:** The final training, validation, and test errors were close for both selected configurations, suggesting good generalization on the held-out samples.

The final BP configuration achieved a test MSE of approximately:

\[
1.61\times10^{-6}
\]

The final FBP configuration achieved a test MSE of approximately:

\[
8.05\times10^{-5}
\]

Although BP achieved lower error in the selected experiments, the two configurations used different hidden-layer sizes, learning rates, and training budgets. Therefore, this result should not be interpreted as proof that BP is inherently superior to FBP.

Overall, the experiments demonstrate that a properly configured MLP can approximate the Z1 function with high accuracy. They also highlight the importance of bias terms, network capacity, learning-rate selection, and validation-based model evaluation.

### 7.1. Limitations and Future Improvements

Several improvements could be considered in future work:

- Testing additional hidden-layer sizes beyond the evaluated range.
- Investigating a wider range of learning rates.
- Extending the FBP training experiment to investigate convergence beyond 40,000 epochs.
- Comparing BP and FBP under equivalent computational budgets.
- Evaluating additional weight initialization strategies.
- Performing multiple runs with different random seeds to assess result variability.

These improvements could provide a more comprehensive understanding of the network's approximation capabilities and training behavior.
