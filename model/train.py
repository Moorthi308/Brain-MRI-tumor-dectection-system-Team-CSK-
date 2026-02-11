import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import CSVLogger
import numpy as np
import os

# ===================== CONFIG =====================
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

EPOCHS_STAGE_1 = 15   # Feature extraction

LR_STAGE_1 = 1e-3

NUM_CLASSES = 4

dataset_dir = "dataset"
train_dir = os.path.join(dataset_dir, "Training")
test_dir = os.path.join(dataset_dir, "Testing")

model_save_path = os.path.join("model", "brain_mri_model.h5")

# ===================== TRAIN FUNCTION =====================
def train_model():

    # --------- Dataset check ---------
    if not os.path.exists(train_dir) or not os.path.exists(test_dir):
        print("❌ Dataset not found. Run this script from project root.")
        return

    # --------- Data Augmentation (medical-safe) ---------
    train_datagen = ImageDataGenerator(
        # rescale=1./255,  <-- REMOVED: EfficientNet expects [0, 255]
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.05,
        height_shift_range=0.05,
        horizontal_flip=False,
        fill_mode='nearest'
    )

    val_datagen = ImageDataGenerator() # No rescale needed

    # --------- Load datasets ---------
    print("📂 Loading training data...")
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )

    print("📂 Loading validation data...")
    validation_generator = val_datagen.flow_from_directory(
        test_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    print("🧠 Class indices:", train_generator.class_indices)

    # --------- Class Weights (Calculated) ---------
    class_weights = {
        0: 1.08,  # Glioma
        1: 1.07,  # Meningioma
        2: 0.90,  # No Tumor
        3: 0.98   # Pituitary
    }

    # ===================== MODEL =====================
    print("⚙️ Building EfficientNet-B0 model...")

    base_model = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    # --------- Stage 1: Freeze backbone ---------
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    outputs = Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=outputs)

    model.compile(
        optimizer=Adam(learning_rate=LR_STAGE_1),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    # ===================== CALLBACKS =====================
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        model_save_path,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_accuracy',
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )

    csv_logger = CSVLogger(os.path.join("model", "training_log.csv"), append=True)

    callbacks = [checkpoint, reduce_lr, early_stopping, csv_logger]

    # ===================== TRAIN STAGE 1 =====================
    print("🚀 Stage 1 Training (feature extraction)...")
    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=EPOCHS_STAGE_1,
        class_weight=class_weights,
        callbacks=callbacks
    )

    #Save history as numpy file
    np.save(os.path.join("model", "history.npy"), history.history)
    print("✅ Training history saved to model/history.npy and model/training_log.csv")
    
    return history



    # ===================== SAVE MODEL =====================
    # Model is already saved by ModelCheckpoint (best version)
    print(f"✅ Best model saved successfully at {model_save_path}")

# ===================== MAIN =====================
if __name__ == "__main__":
    train_model()
