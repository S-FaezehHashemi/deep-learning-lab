
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CURRENT_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

sys.path.insert(0, str(CURRENT_DIR))

from data_z2 import prepare_z2_data
from model_z2 import DeepMLP


# کانفیگ های ازمایش
N_SAMPLES = 20000
HIDDEN1 = 5
HIDDEN2 = 30
LEARNING_RATE = 0.01
EPOCHS = 300
SEED = 42


def main():
    print("BP Overtraining Experiment Started")
    data = prepare_z2_data(n_samples=N_SAMPLES,seed=SEED)

    model = DeepMLP(
    input_size=3,
    hidden1_size=HIDDEN1,
    hidden2_size=HIDDEN2,
    output_size=1,
    use_bias=True
)

    # Train با online BP
    history = model.train_online(
        data["X_train"],
        data["y_train"],
        data["X_val"],
        data["y_val"],
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE
    )

    # ارزیابی بهترین مدل
    test_loss = model.calculate_loss(data["y_test"], model.forward(data["X_test"]))

    print("\nExperiment Results")
    print("------------------")
    print(f"Best Epoch: {history['best_epoch']}")
    print(f"Best Validation Loss: {history['best_val_loss']:.8f}")
    print(f"Test Loss: {test_loss:.8f}")

    # سیو
    results_dir = PROJECT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    results = pd.DataFrame({
        "epoch": np.arange(1, len(history["train_loss"]) + 1),
        "train_loss": history["train_loss"],
        "validation_loss": history["val_loss"]
    })

    results.to_csv(results_dir / "z2_bp_overtraining_history.csv", index=False)

    # نمودار یادگیری
    plt.figure(figsize=(10, 6))
    plt.plot( results["epoch"], results["train_loss"], label="Training Loss")
    plt.plot(results["epoch"], results["validation_loss"], label="Validation Loss")
    plt.axvline(history["best_epoch"],linestyle="--",label=f"Best Epoch: {history['best_epoch']}")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("BP Overtraining Analysis - Z2")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(results_dir / "z2_bp_overtraining.png",dpi=300)
    plt.show()

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()
