import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import cv2
import os

# Load model without recompiling (used only for prediction)
model = load_model("models/chest_model_densenet_binary_final.h5", compile=False)

# Class labels
class_names = {0: "normal", 1: "infected"}

# Prediction image size
IMAGE_SIZE = (224, 224)

def predict_chest(image_path):
    # Load and preprocess
    img = Image.open(image_path).convert("RGB")  # ensure 3 channels
    img = img.resize(IMAGE_SIZE)

    # Optional: comment out filter if misbehaving
    # img_np = np.array(img)
    # img_np = cv2.bilateralFilter(img_np, 9, 75, 75)
    # img = Image.fromarray(img_np)

    img_array = image.img_to_array(img) / 255.0  # normalize
    img_array = np.expand_dims(img_array, axis=0)

    # Model prediction
    raw_pred = model.predict(img_array)[0][0]
    predicted_class = int(raw_pred > 0.5)
    confidence = float(raw_pred) if predicted_class == 1 else 1 - float(raw_pred)

    # Debug print (for Streamlit log)
    print(f"🔍 Raw Prediction Score: {raw_pred:.4f}")

    if predicted_class == 1:
        diagnosis = "Structural chest anomaly detected. Please consult a specialist."
    else:
        diagnosis = "No structural chest anomaly detected."

    return class_names[predicted_class], confidence, diagnosis
