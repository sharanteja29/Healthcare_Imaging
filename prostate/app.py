import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import nibabel as nib
import tempfile
from scipy.ndimage import zoom

st.set_page_config(page_title="Prostate MRI Segmentation", layout="centered")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("unet_model_magrande.h5", compile=False)

model = load_model()
input_size = model.input_shape[1:3]  # e.g., (128, 128)

class_colors = {
    0: (0, 0, 0),       # Background
    1: (255, 0, 0),     # Class 1
    2: (0, 255, 0),     # Class 2
}

def preprocess_slice(slice_2d, target_size):
    if slice_2d.ndim == 3:
        slice_2d = slice_2d[:, :, 0]  # Use first channel if multi-channel
    assert slice_2d.ndim == 2, f"Expected 2D slice, got shape {slice_2d.shape}"
    zoom_factors = [target_size[0] / slice_2d.shape[0], target_size[1] / slice_2d.shape[1]]
    slice_resized = zoom(slice_2d, zoom_factors, order=1)
    norm = (slice_resized - np.min(slice_resized)) / (np.ptp(slice_resized) + 1e-8)
    img = np.expand_dims(norm, axis=(0, -1))  # Shape: (1, H, W, 1)
    return img, norm

def mask_to_rgb(prediction):
    class_map = np.argmax(prediction[0], axis=-1)  # Shape: (H, W)
    rgb = np.zeros((*class_map.shape, 3), dtype=np.uint8)
    for class_id, color in class_colors.items():
        rgb[class_map == class_id] = color
    return Image.fromarray(rgb)

st.title("🧠 Prostate MRI/Image Segmentation using U-Net")

uploaded_file = st.file_uploader("Upload .nii, .nii.gz, .jpg, .jpeg, or .png", type=["nii", "nii.gz", "jpg", "jpeg", "png"])

if uploaded_file:
    file_type = uploaded_file.type

    # Case 1: NIfTI file (3D scan)
    if file_type in ["application/octet-stream", "application/nii", "application/gzip"]:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".nii") as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_filepath = tmp_file.name
        img_obj = nib.load(tmp_filepath)
        data = img_obj.get_fdata()

        st.success(f"✅ NIfTI volume loaded: {data.shape}")
        max_slice = data.shape[2] - 1
        slice_idx = st.slider("Select MRI Slice", 0, max_slice, max_slice // 2)
        slice_2d = data[:, :, slice_idx]
        input_tensor, norm_slice = preprocess_slice(slice_2d, input_size)

    # Case 2: 2D image file (JPG, PNG, etc.)
    elif file_type.startswith("image/"):
        img_pil = Image.open(uploaded_file).convert("L")  # Convert to grayscale
        img_np = np.array(img_pil)
        st.success(f"✅ Image loaded: {img_np.shape}")
        input_tensor, norm_slice = preprocess_slice(img_np, input_size)

    else:
        st.error("❌ Unsupported file type")
        st.stop()

    # Predict segmentation
    prediction = model.predict(input_tensor)
    mask_rgb = mask_to_rgb(prediction)

    st.subheader("🖼️ Input Image")
    st.image(norm_slice, width=300, clamp=True)

    st.subheader("🧠 Predicted Mask")
    st.image(mask_rgb, width=300)

    st.subheader("🔍 Overlay")
    slice_rgb = Image.fromarray(np.uint8(np.stack([norm_slice]*3, axis=-1) * 255)).resize(mask_rgb.size)
    overlay = Image.blend(slice_rgb, mask_rgb, alpha=0.5)
    st.image(overlay, width=300)
