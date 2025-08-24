import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# Load model
model = load_model("models/brain_tumor_model.h5", compile=False)

# Labels
class_names = {0: "no tumor", 1: "tumor"}

# ✅ Preprocessing function
def preprocess_brain(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# ✅ Prediction function
def predict_brain(image_path):
    img_array = preprocess_brain(image_path)
    prediction = model.predict(img_array)[0][0]
    predicted_class = int(prediction > 0.5)
    confidence = float(prediction) if predicted_class == 1 else 1 - float(prediction)

    if predicted_class == 1:
        diagnosis = "Tumor detected. Please consult a neurologist for further diagnosis."
    else:
        diagnosis = "No tumor detected."

    return class_names[predicted_class], confidence, diagnosis
