
import numpy as np


class DeepMLP:
    """
    Two-hidden-layer MLP for Z2 function approximation.

    Architecture:
        Input (3) -> Hidden 1 (5) -> Hidden 2 (H) -> Output (1)

    Hidden activation: TanSig (tanh)
    Output activation: Linear
    Loss: Mean Squared Error
    """

    def __init__(
        self,
        input_size=3,
        hidden1_size=5,
        hidden2_size=10,
        output_size=1,
        use_bias=True,
        seed=42
    ):
        self.use_bias = use_bias
        rng = np.random.default_rng(seed)

        # Xavier initialization for tanh hidden layers
        self.W1 = rng.normal(
            0, np.sqrt(1 / input_size),
            (input_size, hidden1_size)
        )
        self.W2 = rng.normal(
            0, np.sqrt(1 / hidden1_size),
            (hidden1_size, hidden2_size)
        )
        self.W3 = rng.normal(
            0, np.sqrt(1 / hidden2_size),
            (hidden2_size, output_size)
        )

        self.b1 = np.zeros((1, hidden1_size))
        self.b2 = np.zeros((1, hidden2_size))
        self.b3 = np.zeros((1, output_size))

    def forward(self, X):
        """Forward propagation."""

        self.z1 = X @ self.W1
        if self.use_bias:
            self.z1 += self.b1

        self.a1 = np.tanh(self.z1)

        self.z2 = self.a1 @ self.W2
        if self.use_bias:
            self.z2 += self.b2

        self.a2 = np.tanh(self.z2)

        self.z3 = self.a2 @ self.W3
        if self.use_bias:
            self.z3 += self.b3

        return self.z3

    @staticmethod
    def calculate_loss(y_true, y_pred):
        """Mean Squared Error."""
        return np.mean((y_true - y_pred) ** 2)

    def backward(self, X, y_true, y_pred):
        """Backpropagation for a batch of samples."""

        m = X.shape[0]

        # Output layer: linear activation
        delta3 = (2 / m) * (y_pred - y_true)

        dW3 = self.a2.T @ delta3
        db3 = np.sum(delta3, axis=0, keepdims=True)

        # Second hidden layer: tanh
        delta2 = (delta3 @ self.W3.T) * (1 - self.a2 ** 2)

        dW2 = self.a1.T @ delta2
        db2 = np.sum(delta2, axis=0, keepdims=True)

        # First hidden layer: tanh
        delta1 = (delta2 @ self.W2.T) * (1 - self.a1 ** 2)

        dW1 = X.T @ delta1
        db1 = np.sum(delta1, axis=0, keepdims=True)

        if not self.use_bias:
            db1 = np.zeros_like(db1)
            db2 = np.zeros_like(db2)
            db3 = np.zeros_like(db3)

        return dW1, db1, dW2, db2, dW3, db3

    def update_parameters(self, gradients, learning_rate):
        """Gradient descent update."""

        dW1, db1, dW2, db2, dW3, db3 = gradients

        self.W1 -= learning_rate * dW1
        self.W2 -= learning_rate * dW2
        self.W3 -= learning_rate * dW3

        if self.use_bias:
            self.b1 -= learning_rate * db1
            self.b2 -= learning_rate * db2
            self.b3 -= learning_rate * db3

    
    def train_with_validation(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        epochs=1000,
        learning_rate=0.01
    ):
        """Full Back Propagation with best-weight restoration."""

        history = {
            "train_loss": [],
            "val_loss": []
        }

        best_val_loss = float("inf")
        best_epoch = 0
        best_parameters = None

        for epoch in range(epochs):

            # Forward propagation on all training samples
            y_pred = self.forward(X_train)

            # Calculate average gradients
            gradients = self.backward(
                X_train, y_train, y_pred
            )

            # One update using averaged gradients
            self.update_parameters(
                gradients, learning_rate
            )

            # Evaluate after update
            train_pred = self.forward(X_train)
            val_pred = self.forward(X_val)

            train_loss = self.calculate_loss(
                y_train, train_pred
            )
            val_loss = self.calculate_loss(
                y_val, val_pred
            )

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            # Save best model parameters
            if np.isfinite(val_loss) and val_loss < best_val_loss:

                best_val_loss = val_loss
                best_epoch = epoch + 1

                best_parameters = [
                    self.W1.copy(),
                    self.b1.copy(),
                    self.W2.copy(),
                    self.b2.copy(),
                    self.W3.copy(),
                    self.b3.copy()
                ]

            if (epoch + 1) % 100 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"Train Loss: {train_loss:.6f} | "
                    f"Validation Loss: {val_loss:.6f}"
                )

        # Restore best weights
        if best_parameters is not None:

            (
                self.W1,
                self.b1,
                self.W2,
                self.b2,
                self.W3,
                self.b3
            ) = best_parameters

        else:
            raise FloatingPointError(
                "Training failed: no finite validation loss."
            )

        history["best_epoch"] = best_epoch
        history["best_val_loss"] = best_val_loss

        print(
            f"\nBest model restored from epoch {best_epoch}"
        )

        return history


    def train_online(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        epochs=1000,
        learning_rate=0.001
    ):
        """Online Back Propagation with best-weight restoration."""

        history = {
            "train_loss": [],
            "val_loss": []
        }

        best_val_loss = float("inf")
        best_epoch = 0
        best_parameters = None

        n_samples = X_train.shape[0]
        rng = np.random.default_rng(42)
        for epoch in range(epochs):

            # Shuffle training samples
            indices = rng.permutation(n_samples)
            # Online BP: update weights after each sample
            for i in indices:

                X_sample = X_train[i:i + 1]
                y_sample = y_train[i:i + 1]

                y_pred = self.forward(X_sample)

                gradients = self.backward(
                    X_sample,
                    y_sample,
                    y_pred
                )

                self.update_parameters(
                    gradients,
                    learning_rate
                )

            # Evaluate after completing the epoch
            train_pred = self.forward(X_train)
            val_pred = self.forward(X_val)

            train_loss = self.calculate_loss(
                y_train,
                train_pred
            )

            val_loss = self.calculate_loss(
                y_val,
                val_pred
            )

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            # Save best model parameters
            if np.isfinite(val_loss) and val_loss < best_val_loss:

                best_val_loss = val_loss
                best_epoch = epoch + 1

                best_parameters = [
                    self.W1.copy(),
                    self.b1.copy(),
                    self.W2.copy(),
                    self.b2.copy(),
                    self.W3.copy(),
                    self.b3.copy()
                ]

            if (epoch + 1) % 10 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"Train Loss: {train_loss:.6f} | "
                    f"Validation Loss: {val_loss:.6f}"
                )

        # Restore best weights
        if best_parameters is not None:

            (
                self.W1,
                self.b1,
                self.W2,
                self.b2,
                self.W3,
                self.b3
            ) = best_parameters

        else:
            raise FloatingPointError(
                "Training failed: no finite validation loss."
            )

        history["best_epoch"] = best_epoch
        history["best_val_loss"] = best_val_loss

        print(
            f"\nBest model restored from epoch {best_epoch}"
        )

        return history
