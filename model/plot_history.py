import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

def plot_history():
    log_path = os.path.join("model", "training_log.csv")
    npy_path = os.path.join("model", "history.npy")
    
    try:
        if os.path.exists(log_path):
            print(f"Reading history from {log_path}")
            data = pd.read_csv(log_path)
            history = data.to_dict(orient='list')
        elif os.path.exists(npy_path):
            print(f"Reading history from {npy_path}")
            history = np.load(npy_path, allow_pickle=True).item()
        else:
            print("❌ No training history found. Please run train.py first.")
            return

        # Plot Accuracy
        plt.figure(figsize=(10, 5))
        plt.plot(history['accuracy'], label='Train Accuracy')
        plt.plot(history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.ylabel('Accuracy')
        plt.xlabel('Epoch')
        plt.legend(loc='lower right')
        plt.savefig(os.path.join("model", "accuracy_plot.png"))
        print("✅ Accuracy plot saved to model/accuracy_plot.png")
        plt.show()

        # Plot Loss
        plt.figure(figsize=(10, 5))
        plt.plot(history['loss'], label='Train Loss')
        plt.plot(history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.ylabel('Loss')
        plt.xlabel('Epoch')
        plt.legend(loc='upper right')
        plt.savefig(os.path.join("model", "loss_plot.png"))
        print("✅ Loss plot saved to model/loss_plot.png")
        plt.show()

    except Exception as e:
        print(f"An error occurred while plotting: {e}")

if __name__ == "__main__":
    plot_history()
