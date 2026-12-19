
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from data import generate_dataset
from model import MLP


# تنظیمات ازمایش
HIDDEN_SIZE = 20
LEARNING_RATE = 0.2
EPOCHS = 40000
RANDOM_SEED = 42

# تولید دیتاست
X, y = generate_dataset(n_points=100, a=1, b=2)

# جداکردن: 70% train, 15% validation, 15% test
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=RANDOM_SEED)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=RANDOM_SEED)

# نرمال کردن مقادیر ورودی
X_train = X_train / 10.0
X_val = X_val / 10.0
X_test = X_test / 10.0

results = {}
histories = {}

# اموزش دو مدل
for use_bias in [True, False]:

    model_name = "With Bias" if use_bias else "Without Bias"
    print(f"\nTraining model: {model_name}")

    model = MLP(
        input_size=2,
        hidden_size=HIDDEN_SIZE,
        output_size=1,
        learning_rate=LEARNING_RATE,
        use_bias=use_bias,
        random_seed=RANDOM_SEED
    )

    train_history, val_history = model.train_with_validation(X_train, y_train,X_val, y_val,epochs=EPOCHS)
    best_epoch = int(np.argmin(val_history)) + 1
    best_val_loss = float(np.min(val_history))
    final_train_loss = float(train_history[-1])
    histories[model_name] = {"train": train_history,"validation": val_history}
    results[model_name] = {"best_epoch": best_epoch,"best_validation_mse": best_val_loss,"final_training_mse": final_train_loss}
    print("Best epoch:", best_epoch)
    print("Best validation MSE:", best_val_loss)
    print("Final training MSE:", final_train_loss)


# ذخیره نتایج
os.makedirs("../results", exist_ok=True)
results_df = pd.DataFrame(results).T
results_df.index.name = "Model"
results_df.to_csv("../results/bias_comparison.csv")
print("\nComparison Results:")
print(results_df)


# نمودار training و validation loss
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for model_name, history in histories.items():
    axes[0].plot(history["train"],label=model_name)
    axes[1].plot(history["validation"],label=model_name)

axes[0].set_title("Training Loss Comparison")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("MSE")
axes[0].legend()
axes[0].grid(True)

axes[1].set_title("Validation Loss Comparison")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("MSE")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("../results/bias_comparison.png", dpi=300)
plt.show()

print("\nExperiment completed successfully.")
print("Results saved in the results directory.")
