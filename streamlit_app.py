import streamlit as st
from PIL import Image
import tempfile
import os

from brain_predictor import predict_brain
from lung_predictor import predict_lung
from chest_predictor import predict_chest

st.set_page_config(page_title="Health Imaging Diagnostic System", layout="centered")

st.title("🧠🫁 Health Imaging Diagnostic System")
st.write("Upload a scan image and select the organ to detect anomalies.")

# Organ selection
organ = st.selectbox("Choose the organ", ["Brain", "Lung", "Chest"])

# File upload
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display image
    st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)

    # Save temp image file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_file:
        tmp_file.write(uploaded_file.getbuffer())
        tmp_path = tmp_file.name

    # Predict
    st.markdown("---")
    st.subheader("🩺 Prediction Result")

    if organ == "Brain":
        result, confidence, diagnosis = predict_brain(tmp_path)
    elif organ == "Lung":
        result, confidence, diagnosis = predict_lung(tmp_path)
    elif organ == "Chest":
        result, confidence, diagnosis = predict_chest(tmp_path)

    st.success(f"**Prediction:** {result.upper()}")
    st.info(f"**Diagnostic Assistance:**\n{diagnosis}")

    # Cleanup
    os.remove(tmp_path)
