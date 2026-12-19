
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split

from data import generate_dataset
from model import MLP


# تولید دیتاست
X, y = generate_dataset(n_points=100, a=1, b=2)

# نرمال کردن ورودی
X = X / 10.0

# جدا کردن train, validation و test
X_train, X_temp, y_train, y_temp = train_test_split(X, y,test_size=0.30,random_state=42,shuffle=True)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp,test_size=0.50,random_state=42,shuffle=True)

# کانفیگ مدل
model = MLP(
    input_size=2,
    hidden_size=20,
    output_size=1,
    learning_rate=0.2,
    use_bias=True,
    random_seed=42
)

epochs = 40000


print("Training started...")

train_history, val_history = model.train_with_validation(X_train, y_train,X_val, y_val,epochs=epochs)
print("Training completed")


# ارزیابی نهایی روی Train, Validation, و Test 

y_train_pred = model.forward(X_train)
y_val_pred = model.forward(X_val)
y_test_pred = model.forward(X_test)

train_mse = model.calculate_loss(y_train, y_train_pred)
val_mse = model.calculate_loss(y_val, y_val_pred)
test_mse = model.calculate_loss(y_test, y_test_pred)

print("\n========== Final Model Evaluation ==========")
print(f"Training MSE:   {train_mse:.8f}")
print(f"Validation MSE: {val_mse:.8f}")
print(f"Test MSE:       {test_mse:.8f}")

# پیدا کردن ایپاک بهینه با  validation MSE
best_epoch = int(np.argmin(val_history)) + 1
best_val_mse = min(val_history)

print("\n========== Optimal Epoch Results ==========")
print("Optimal Epoch:", best_epoch)
print(f"Best Validation MSE: {best_val_mse:.8f}")


plt.figure(figsize=(10, 6))
plt.plot( range(1, epochs + 1),train_history,label="Training MSE")
plt.plot(range(1, epochs + 1),val_history,label="Validation MSE")
plt.axvline(best_epoch,linestyle="--",label=f"Optimal Epoch = {best_epoch}")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("Training and Validation Loss - Z1 MLP")
plt.legend()
plt.grid(True, alpha=0.3)

# ذخیره نتایج
project_dir = Path(__file__).resolve().parents[1]
results_dir = project_dir / "results"
results_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(results_dir / "z1_optimal_epoch.png",dpi=300,bbox_inches="tight")
plt.show()
plt.close()
history_df = pd.DataFrame({"Epoch": range(1, epochs + 1),"Training MSE": train_history,"Validation MSE": val_history})
history_df.to_csv(results_dir / "z1_epoch_history.csv",index=False)
print("\nResults saved successfully.")

last_1000_val = val_history[-1000:]
last_1000_train = train_history[-1000:]

print("\n========== Convergence Analysis ==========")

print(
    "Last 1000 epochs - Training MSE range:",f"{min(last_1000_train):.10f}","to",f"{max(last_1000_train):.10f}")

print("Last 1000 epochs - Validation MSE range:",f"{min(last_1000_val):.10f}","to",f"{max(last_1000_val):.10f}")

print("Validation improvement in last 1000 epochs:",f"{last_1000_val[0] - last_1000_val[-1]:.10f}")
