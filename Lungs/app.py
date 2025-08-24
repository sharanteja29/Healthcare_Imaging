import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import cv2
import os

# Load model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("strong_lung_unet_final.h5", compile=False)
    return model

model = load_model()

st.set_page_config(page_title="Lung CT Segmentation", layout="centered")
st.title("🫁 Lung CT Tumor Segmentation")
st.write("Upload a CT image to visualize segmented tumor regions.")

uploaded_file = st.file_uploader("Upload a CT Image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")
    image_resized = image.resize((256, 256))
    image_array = np.array(image_resized) / 255.0
    input_img = np.expand_dims(image_array, axis=(0, -1))  # Shape: (1, 256, 256, 1)

    prediction = model.predict(input_img)[0, :, :, 0]
    binary_mask = (prediction > 0.5).astype(np.uint8)

    st.subheader("Input Image")
    st.image(image, caption="Uploaded CT Image", use_column_width=True)

    st.subheader("Predicted Tumor Mask")
    st.image(binary_mask * 255, caption="Segmentation Mask", use_column_width=True, clamp=True)

    # Optional overlay
    overlay = np.array(image_resized).astype(np.uint8)
    color_mask = (binary_mask * 255).astype(np.uint8)
    overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
    overlay[:, :, 1] = np.maximum(overlay[:, :, 1], color_mask)  # Add mask in green

    st.subheader("Overlay (Image + Mask)")
    st.image(overlay, caption="Overlay View", use_column_width=True)

    # Optional download
    st.download_button("Download Mask", data=Image.fromarray(binary_mask * 255).convert("L").tobytes(), file_name="predicted_mask.png")
