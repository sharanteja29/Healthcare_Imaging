import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# Load the model
model = tf.keras.models.load_model("models/brain_tumor_model.h5")

def predict_brain(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    prediction = model.predict(img_array)[0][0]
    
    if prediction > 0.5:
        return "Anomaly Detected", "🧠 Suggest: Consult neurologist or further MRI screening."
    else:
        return "No Anomaly", "✅ Brain appears normal."
