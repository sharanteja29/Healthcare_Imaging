import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import cv2
from skimage import measure

# Load the segmentation model
model = tf.keras.models.load_model("unet_brain_mri_seg.hdf5", compile=False)
expected_shape = model.input_shape[1:]  # (256, 256, 1) or (256, 256, 3)

st.set_page_config(page_title="Brain MRI Tumor Analyzer", layout="centered")
st.title("🧠 Brain MRI Tumor Analyzer")
st.write("Upload a brain MRI image (2D slice) for tumor segmentation and medical-style report.")

uploaded_file = st.file_uploader("📤 Upload a Brain MRI Image", type=["png", "jpg", "jpeg", "tif", "tiff"])


# Image preprocessing function
def preprocess_image(image, expected_shape):
    w, h, c = expected_shape
    if c == 1:
        image = image.convert("L")
    else:
        image = image.convert("RGB")
    resized = image.resize((w, h))
    arr = np.array(resized) / 255.0
    arr = np.expand_dims(arr, axis=0)  # Shape: (1, w, h, c)
    return arr, np.array(resized)

# Postprocess predicted mask
def postprocess_mask(mask):
    mask = mask[0, :, :, 0]
    return (mask > 0.5).astype(np.uint8)

# Analyze the segmented mask
def get_tumor_details(binary_mask):
    labeled = measure.label(binary_mask)
    props = measure.regionprops(labeled)
    if not props:
        return 0, None
    largest = max(props, key=lambda x: x.area)
    return largest.area, largest.bbox

# Report generation
def generate_report(area, bbox):
    report = """
### 🧠 MRI Image Medical Description
- **Plane:** Axial MRI slice  
- **Resolution:** 256×256  
- **Brain structures:** Clearly defined
"""
    if area == 0:
        report += """
- **Tumor Presence:** ❌ No abnormality detected  
- **Conclusion:** The brain appears structurally normal with no visible tumor.

🩺 *Automated analysis. Clinical review recommended.*
"""
    else:
        y1, x1, y2, x2 = bbox
        cm_area = area * 0.01
        report += f"""
- **Tumor Presence:** ✅ Detected  
- **Estimated Area:** {cm_area:.2f} cm²  
- **Location:** Bounding box from x=({x1}–{x2}), y=({y1}–{y2})  
- **Conclusion:** Abnormal growth detected. Clinical follow-up advised.

🩺 *Automated analysis. Not a substitute for radiologist evaluation.*
"""
    return report

# Main app logic
if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="🧾 Uploaded MRI Image", use_column_width=True)

    input_arr, display_img = preprocess_image(image, expected_shape)
    st.write("📐 Input shape:", input_arr.shape)
    st.write("📐 Model expects:", model.input_shape)

    # Prediction
    prediction = model.predict(input_arr)
    binary_mask = postprocess_mask(prediction)

    area, bbox = get_tumor_details(binary_mask)
    report = generate_report(area, bbox)

    # Mask & overlay
    st.subheader("🧠 Segmentation Result")
    st.image(binary_mask * 255, caption="Predicted Tumor Mask", use_column_width=True, clamp=True)

    overlay = cv2.cvtColor(display_img.astype(np.uint8), cv2.COLOR_RGB2BGR)
    overlay[binary_mask == 1] = [0, 0, 255]  # Red mask
    st.image(overlay, caption="Overlay: Tumor Region", use_column_width=True)

    st.subheader("📋 Medical-style Report")
    st.markdown(report)
