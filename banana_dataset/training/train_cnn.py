import os
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np

# ---------------- PATHS ----------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

TRAIN_DIR = os.path.join(BASE_DIR, "training")
# TRAIN_DIR = os.path.join(BASE_DIR, "banana_dataset", "training")
VAL_DIR = os.path.join(BASE_DIR, "validation")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "banana_cnn.keras")  # ✅ unified path

os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------- PARAMETERS ----------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

# ---------------- DATA GENERATORS ----------------
train_gen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)

val_gen = ImageDataGenerator(rescale=1.0 / 255)

train_data = train_gen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

val_data = val_gen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

print("Class indices:", train_data.class_indices)

# ---------------- CNN MODEL ----------------
model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(224, 224, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(train_data.num_classes, activation="softmax")
])

# ---------------- COMPILE ----------------
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ---------------- TRAIN ----------------
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

# ---------------- SAVE MODEL ----------------
model.save(MODEL_PATH)  # ✅ saves as banana_cnn.keras
print(f"✅ Model saved successfully at: {MODEL_PATH}")

# ---------------- LOAD MODEL ----------------
loaded_model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# ---------------- INFERENCE EXAMPLE ----------------
# Replace 'sample.jpg' with your actual test image
img_path = os.path.join(BASE_DIR, "sample.jpg")
img = load_img(img_path, target_size=IMG_SIZE)   # ✅ use load_img directly
img_array = img_to_array(img) / 255.0            # ✅ use img_to_array directly
img_array = np.expand_dims(img_array, axis=0)    # add batch dimension

predictions = loaded_model.predict(img_array)
predicted_class = np.argmax(predictions, axis=1)

# Map back to class labels
class_labels = {v: k for k, v in train_data.class_indices.items()}
print("Predicted class index:", predicted_class[0])
print("Predicted class label:", class_labels[predicted_class[0]])
