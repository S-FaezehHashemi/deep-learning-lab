
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split

from data import generate_dataset
from model import MLP


# تولید دیتاست
X, y = generate_dataset(n_points=100, a=1, b=2)

# نرمال کردن ورودی ها
X = X / 10.0

# جدا کردن train, validation و test
X_train, X_temp, y_train, y_temp = train_test_split(X, y,test_size=0.30,random_state=42,shuffle=True)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp,test_size=0.50,random_state=42,shuffle=True)

#  Fine-tuning تنظیمات
learning_rates = [0.05, 0.075, 0.1, 0.125, 0.15, 0.2]
hidden_size = 20
epochs = 10000
results = []
print("Fine-tuning learning rate experiment started.\n")

# Train models
for lr in learning_rates:
    print(f"Training with learning rate = {lr} ...")
    model = MLP(
        input_size=2,
        hidden_size=hidden_size,
        output_size=1,
        learning_rate=lr,
        use_bias=True,
        random_seed=42
    )

    loss_history = model.train(X_train,y_train,epochs=epochs)

    # Validation ارزیابی
    val_predictions = model.forward(X_val)
    val_mse = model.calculate_loss(y_val, val_predictions)

    # چک کردن پایداری عددی
    if not np.isfinite(val_mse):
        print("Warning: Unstable training detected.")
        val_mse = np.inf
    results.append({"Learning Rate": lr,"Validation MSE": val_mse,"Final Training MSE": loss_history[-1] })
    print(f"Validation MSE: {val_mse:.8f}")
    print(f"Final Training MSE: {loss_history[-1]:.8f}\n")

# نمایش نتایج
results_df = pd.DataFrame(results)
print("\n========== Fine-tuning Results ==========")
print(results_df.to_string(index=False))

# انتخاب بهترین اتا با validation MSE
best_index = results_df["Validation MSE"].idxmin()
best_result = results_df.loc[best_index]
best_lr = best_result["Learning Rate"]
print("\nBest Learning Rate:", best_lr)
print("Best Validation MSE:",f"{best_result['Validation MSE']:.8f}")
plt.figure(figsize=(9, 6))
plt.plot(results_df["Learning Rate"],results_df["Validation MSE"],marker="o",linewidth=2)
plt.xlabel("Learning Rate")
plt.ylabel("Validation MSE")
plt.title("Fine-tuning Learning Rate")
plt.grid(True, alpha=0.3)
project_dir = Path(__file__).resolve().parents[1]
results_dir = project_dir / "results"
results_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(results_dir / "learning_rate_fine_experiment.png",dpi=300,bbox_inches="tight")
plt.show()
plt.close()
results_df.to_csv( results_dir / "learning_rate_fine_experiment.csv", index=False)
print("\nResults and plot saved successfully.")
