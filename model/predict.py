import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image, ImageOps
import os

# ===================== CONSTANTS =====================
IMG_SIZE = (224, 224)
MODEL_PATH = os.path.join("model", "brain_mri_model.h5")

# ⚠️ Must match train_generator.class_indices exactly
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

# ===================== LOAD MODEL =====================
def load_trained_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"❌ Model not found at {MODEL_PATH}. Train the model first."
        )
    print(f"✅ Loading model from {MODEL_PATH}")
    return tf.keras.models.load_model(MODEL_PATH)

# ===================== PREPROCESS =====================
def preprocess_image_pil(img: Image.Image):
    """
    Preprocess PIL image for EfficientNet inference
    """
    img = ImageOps.fit(img, IMG_SIZE)
    img_array = image.img_to_array(img)
    # img_array = img_array / 255.0  <-- REMOVED to match training
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def preprocess_image_path(img_path: str):
    """
    Preprocess image from file path
    """
    img = Image.open(img_path).convert("RGB")
    return preprocess_image_pil(img)

# ===================== PREDICTION =====================
def predict_single_image(model, img_input):
    """
    Predict tumor class from a single image
    img_input: PIL Image or image path
    """
    if isinstance(img_input, str):
        img_array = preprocess_image_path(img_input)
    else:
        img_array = preprocess_image_pil(img_input)

    preds = model.predict(img_array, verbose=0)[0]
    class_idx = int(np.argmax(preds))
    confidence = float(np.max(preds))

    return CLASS_NAMES[class_idx], confidence, preds

# ===================== BATCH PREDICTION =====================
def predict_multiple_images(model, image_list):
    """
    Predict multiple images and aggregate results
    image_list: list of PIL images or file paths
    """
    all_preds = []

    for img in image_list:
        _, _, preds = predict_single_image(model, img)
        all_preds.append(preds)

    mean_preds = np.mean(all_preds, axis=0)
    final_class = int(np.argmax(mean_preds))
    confidence = float(np.max(mean_preds))

    return CLASS_NAMES[final_class], confidence, mean_preds

# ===================== CLI / TEST =====================
if __name__ == "__main__":
    print("🧠 Brain MRI Tumor Prediction (EfficientNet-B0)")
    print("---------------------------------------------")

    try:
        model = load_trained_model()
    except Exception as e:
        print(e)
        exit()

    # Test with sample image if exists
    sample_dir = os.path.join("dataset", "Testing", "glioma")
    if os.path.exists(sample_dir):
        files = os.listdir(sample_dir)
        if files:
            img_path = os.path.join(sample_dir, files[0])
            print(f"🔍 Testing on sample image: {img_path}")

            label, conf, _ = predict_single_image(model, img_path)
            print(f"\nPrediction: {label}")
            print(f"Confidence: {conf*100:.2f}%")
        else:
            print("⚠️ No images found in sample directory.")
    else:
        print("⚠️ Sample dataset not found. Please provide an image.")
