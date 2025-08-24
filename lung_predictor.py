import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import cv2

# Load trained lung classification model (multi-class)
model = load_model("models/lung_model_densenet_final.h5", compile=False)

# Class labels — make sure this matches your dataset
class_names = {
    0: "adenocarcinoma",
    1: "large cell carcinoma",
    2: "normal",
    3: "squamous cell carcinoma"
}

# Prediction size
IMAGE_SIZE = (224, 224)

def predict_lung(image_path):
    # Load and preprocess image
    img = Image.open(image_path).convert("RGB")
    img = img.resize(IMAGE_SIZE)

    # Optional enhancement
    # img_np = np.array(img)
    # img_np = cv2.bilateralFilter(img_np, 9, 75, 75)
    # img = Image.fromarray(img_np)

    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    pred_probs = model.predict(img_array)[0]
    predicted_class = int(np.argmax(pred_probs))
    confidence = float(np.max(pred_probs))

    # Diagnosis messages per class
    diagnosis_notes = {
        "normal": "Lung appears healthy with no signs of cancer.",
        "adenocarcinoma": "Detected adenocarcinoma — consult oncology for further imaging and biopsy.",
        "large cell carcinoma": "Detected large cell carcinoma — follow-up with CT and biopsy advised.",
        "squamous cell carcinoma": "Detected squamous cell carcinoma — immediate clinical attention recommended."
    }

    label = class_names[predicted_class]
    diagnosis = diagnosis_notes.get(label, "Diagnosis unavailable.")

    return label, confidence, diagnosis
