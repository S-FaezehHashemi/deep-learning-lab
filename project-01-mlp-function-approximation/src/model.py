
import numpy as np


class MLP:
    """
    Multi-Layer Perceptron with one hidden layer.

    Architecture:
        Input layer -> TanSig hidden layer -> Linear output layer
    """

    def __init__(self,input_size=2,hidden_size=10,output_size=1,learning_rate=0.01,use_bias=True,random_seed=42):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.use_bias = use_bias

        # Reproducible weight initialization
        rng = np.random.default_rng(random_seed)

        # Xavier initialization
        self.W1 = rng.normal(0,np.sqrt(1 / input_size),(input_size, hidden_size))

        self.W2 = rng.normal(0,np.sqrt(1 / hidden_size),(hidden_size, output_size))

        # Bias initialization
        self.b1 = np.zeros((1, hidden_size))
        self.b2 = np.zeros((1, output_size))

    def TanSig(self, x):
        """TanSig activation function."""
        return np.tanh(x)

    def forward(self, X):
        """
        Forward propagation.

        Parameters
        ----------
        X : numpy.ndarray
            Input data with shape (n_samples, input_size).

        Returns
        -------
        numpy.ndarray
            Predicted outputs.
        """

        # Hidden layer
        self.z1 = X @ self.W1

        if self.use_bias:
            self.z1 += self.b1

        self.a1 = self.TanSig(self.z1)

        # Output layer
        self.z2 = self.a1 @ self.W2

        if self.use_bias:
            self.z2 += self.b2

        return self.z2

    def calculate_loss(self, y_true, y_pred):
        """Calculate Mean Squared Error."""
        return np.mean((y_true - y_pred) ** 2)


    def backward(self, X, y_true, y_pred):
        """
        Backpropagation: calculate gradients of the loss.
        """

        m = X.shape[0]

        # Output layer gradient
        delta2 = (2 / m) * (y_pred - y_true)

        self.dW2 = self.a1.T @ delta2
        self.db2 = np.sum(delta2, axis=0, keepdims=True)

        # Hidden layer gradient
        delta1 = (delta2 @ self.W2.T) * (1 - self.a1 ** 2)

        self.dW1 = X.T @ delta1
        self.db1 = np.sum(delta1, axis=0, keepdims=True)

    def update_parameters(self):
        """
        Update weights and biases using Gradient Descent.
        """

        self.W1 -= self.learning_rate * self.dW1
        self.W2 -= self.learning_rate * self.dW2

        if self.use_bias:
            self.b1 -= self.learning_rate * self.db1
            self.b2 -= self.learning_rate * self.db2

    def train(self, X, y, epochs=1000):
        """
        Train the network using Batch Gradient Descent.
        """

        loss_history = []

        for epoch in range(epochs):

            # Forward propagation
            y_pred = self.forward(X)

            # Calculate loss
            loss = self.calculate_loss(y, y_pred)
            loss_history.append(loss)

            # Backpropagation
            self.backward(X, y, y_pred)

            # Gradient descent update
            self.update_parameters()

        return loss_history


    
    def train_online(self, X_train, y_train, X_val, y_val, epochs=1000):
        train_history = []
        val_history = []

        rng = np.random.default_rng(42)

        for epoch in range(epochs):

            # Shuffle training samples at each epoch
            indices = rng.permutation(len(X_train))

            for i in indices:
                X_sample = X_train[i:i+1]
                y_sample = y_train[i:i+1]

                y_pred = self.forward(X_sample)
                self.backward(X_sample, y_sample, y_pred)
                self.update_parameters()

            train_predictions = self.forward(X_train)
            train_loss = self.calculate_loss(
                y_train, train_predictions
            )

            val_predictions = self.forward(X_val)
            val_loss = self.calculate_loss(
                y_val, val_predictions
            )

            train_history.append(train_loss)
            val_history.append(val_loss)

        return train_history, val_history



    def train_with_validation(self, X_train, y_train, X_val, y_val, epochs=10000):
        """
        Train the MLP and track training and validation MSE.
        """

        train_history = []
        val_history = []

        for epoch in range(epochs):

            # Forward propagation on training data
            y_train_pred = self.forward(X_train)

            # Backpropagation
            self.backward(X_train, y_train, y_train_pred)

            # Update parameters
            self.update_parameters()

            # Evaluate training data after update
            train_predictions = self.forward(X_train)
            train_loss = self.calculate_loss(y_train, train_predictions)

            # Evaluate validation data
            val_predictions = self.forward(X_val)
            val_loss = self.calculate_loss(y_val, val_predictions)

            train_history.append(train_loss)
            val_history.append(val_loss)

        return train_history, val_history
