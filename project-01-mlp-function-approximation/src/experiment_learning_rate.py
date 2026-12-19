
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split

from data import generate_dataset
from model import MLP


# تولید دیتاست
X, y = generate_dataset(n_points=100, a=1, b=2)

# نرمال کردن دیتاهای ورودی
X = X / 10.0

# جدا کردن  train  test  validation
X_train, X_temp, y_train, y_temp = train_test_split(X, y,test_size=0.30,random_state=42,shuffle=True)

X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp,test_size=0.50,random_state=42,shuffle=True)

# تنظیم کردن ازمایش
learning_rates = [0.001, 0.005, 0.01, 0.05, 0.1]

hidden_size = 20
epochs = 10000
results = []
print("Learning rate experiment started.\n")

# اموزش و ارزیابی مدل
for lr in learning_rates:
    print(f"Training model with learning rate = {lr} ...")
    model = MLP(
        input_size=2,
        hidden_size=hidden_size,
        output_size=1,
        learning_rate=lr,
        use_bias=True,
        random_seed=42
    )

    loss_history = model.train(X_train,y_train,epochs=epochs)

    # ارزیابی روی  validation
    val_predictions = model.forward(X_val)
    val_mse = model.calculate_loss(y_val, val_predictions)

    # ارزیابی روی test
    test_predictions = model.forward(X_test)
    test_mse = model.calculate_loss(y_test, test_predictions)

    results.append({
        "Learning Rate": lr,
        "Validation MSE": val_mse,
        "Test MSE": test_mse,
        "Final Training MSE": loss_history[-1]
    })

    print(f"Validation MSE: {val_mse:.8f}")
    print(f"Test MSE: {test_mse:.8f}")
    print(f"Final Training MSE: {loss_history[-1]:.8f}\n")

# نمایش نتایج
results_df = pd.DataFrame(results)
print("\n========== Learning Rate Results ==========")
print(results_df.to_string(index=False))
# انتخاب بهترین نرخ یادگیری با استفاده از validation MSE
best_index = results_df["Validation MSE"].idxmin()
best_result = results_df.loc[best_index]
best_lr = best_result["Learning Rate"]
print("\nBest Learning Rate:", best_lr)
print("Best Validation MSE:",f"{best_result['Validation MSE']:.8f}")

# مودار validation MSE
plt.figure(figsize=(9, 6))
plt.plot(results_df["Learning Rate"],results_df["Validation MSE"],marker="o",linewidth=2)
plt.xscale("log")
plt.xlabel("Learning Rate")
plt.ylabel("Validation MSE")
plt.title("Effect of Learning Rate on Validation Error")
plt.grid(True, alpha=0.3)

# ذخیره نتایج
project_dir = Path(__file__).resolve().parents[1]
results_dir = project_dir / "results"
results_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(results_dir / "learning_rate_experiment.png",dpi=300,bbox_inches="tight")
plt.show()
plt.close()
results_df.to_csv(results_dir / "learning_rate_experiment.csv",index=False)
print("\nResults and plot saved successfully.")

