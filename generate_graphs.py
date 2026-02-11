import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve, average_precision_score
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model

# ===================== CONFIG =====================
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
MODEL_PATH = os.path.join("model", "brain_mri_model.h5")
DATA_DIR = "dataset"
TEST_DIR = os.path.join(DATA_DIR, "Testing")
HISTORY_PATH = os.path.join("model", "history.npy")
LOG_PATH = os.path.join("model", "training_log.csv")

# Ensure plots directory exists
os.makedirs("plots", exist_ok=True)

# ===================== LOAD MODEL =====================
if not os.path.exists(MODEL_PATH):
    print(f"Model not found at {MODEL_PATH}. Please train the model first.")
    exit()

print(f"Loading model from {MODEL_PATH}...")
model = load_model(MODEL_PATH)

# ===================== LOAD TEST DATA =====================
if not os.path.exists(TEST_DIR):
    print(f"Test directory not found at {TEST_DIR}.")
    exit()

print("Loading test data...")
test_datagen = ImageDataGenerator() # No rescaling needed as per training script
test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False # IMPORTANT: Do not shuffle for evaluation
)

class_names = list(test_generator.class_indices.keys())
print(f"Classes: {class_names}")

# ===================== GENERATE PREDICTIONS =====================
print("Generating predictions...")
# Get true labels individually
y_true = test_generator.classes 
# Get predicted probabilities
y_pred_probs = model.predict(test_generator, verbose=0)
# Get predicted classes
y_pred_classes = np.argmax(y_pred_probs, axis=1)

# ===================== 1. CONFUSION MATRIX =====================
print("Generating Confusion Matrix...")
cm = confusion_matrix(y_true, y_pred_classes)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig(os.path.join("plots", "confusion_matrix.png"))
plt.close()
print("Saved plots/confusion_matrix.png")

# Print Classification Report
print("\nClassification Report:")
print(classification_report(y_true, y_pred_classes, target_names=class_names))

# ===================== 2. ROC CURVE =====================
print("Generating ROC Curve...")
# Compute ROC curve and ROC area for each class
fpr = dict()
tpr = dict()
roc_auc = dict()
n_classes = len(class_names)

# One-hot encode y_true for ROC/PR curves
y_true_onehot = tf.keras.utils.to_categorical(y_true, num_classes=n_classes)

plt.figure(figsize=(10, 8))
for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_true_onehot[:, i], y_pred_probs[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])
    plt.plot(fpr[i], tpr[i], lw=2, label=f'ROC curve of class {class_names[i]} (area = {roc_auc[i]:0.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join("plots", "roc_curve.png"))
plt.close()
print("Saved plots/roc_curve.png")

# ===================== 3. PRECISION-RECALL CURVE =====================
print("Generating Precision-Recall Curve...")
precision = dict()
recall = dict()
average_precision = dict()

plt.figure(figsize=(10, 8))
for i in range(n_classes):
    precision[i], recall[i], _ = precision_recall_curve(y_true_onehot[:, i], y_pred_probs[:, i])
    average_precision[i] = average_precision_score(y_true_onehot[:, i], y_pred_probs[:, i])
    plt.plot(recall[i], precision[i], lw=2, label=f'PR curve of class {class_names[i]} (AP = {average_precision[i]:0.2f})')

plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig(os.path.join("plots", "precision_recall_curve.png"))
plt.close()
print("Saved plots/precision_recall_curve.png")

# ===================== 4. TRAINING HISTORY =====================
print("Generating Training History Plots...")

history = None

# Prioritize CSV Log as requested
if os.path.exists(LOG_PATH):
    print(f"Loading history from {LOG_PATH}...")
    import pandas as pd
    df = pd.read_csv(LOG_PATH)
    history = {
        'accuracy': df['accuracy'].tolist(),
        'val_accuracy': df['val_accuracy'].tolist(),
        'loss': df['loss'].tolist(),
        'val_loss': df['val_loss'].tolist()
    }
elif os.path.exists(HISTORY_PATH):
    print(f"Loading history from {HISTORY_PATH}...")
    history = np.load(HISTORY_PATH, allow_pickle=True).item()

if history:
    # Plot Accuracy
    plt.figure(figsize=(10, 6))
    plt.plot(history['accuracy'], label='Training Accuracy')
    plt.plot(history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join("plots", "training_accuracy.png"))
    plt.close()
    
    # Plot Loss
    plt.figure(figsize=(10, 6))
    plt.plot(history['loss'], label='Training Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join("plots", "training_loss.png"))
    plt.close()
    print("Saved plots/training_accuracy.png and plots/training_loss.png")
else:
    print("No training history found using standard paths. Skipping history plots.")

print("\nAll graphs generated successfully in the 'plots' folder!")
