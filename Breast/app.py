import streamlit as st
st.set_page_config(page_title="Medical Scan Segmentation", layout="centered")

import numpy as np
import tensorflow as tf
import cv2
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer, Conv2D, Dropout, MaxPool2D, UpSampling2D, BatchNormalization, Add, Multiply, concatenate

from langchain_community.llms import HuggingFaceEndpoint

# ------------------ Custom Layers ------------------
class EncoderBlock(Layer):
    def __init__(self, filters, rate, pooling=True, **kwargs):
        super(EncoderBlock, self).__init__(**kwargs)
        self.filters = filters
        self.rate = rate
        self.pooling = pooling
        self.c1 = Conv2D(filters, kernel_size=3, padding='same', activation='relu', kernel_initializer='he_normal')
        self.drop = Dropout(rate)
        self.c2 = Conv2D(filters, kernel_size=3, padding='same', activation='relu', kernel_initializer='he_normal')
        self.pool = MaxPool2D()

    def call(self, X):
        x = self.c1(X)
        x = self.drop(x)
        x = self.c2(x)
        if self.pooling:
            y = self.pool(x)
            return y, x
        else:
            return x

class AttentionGate(Layer):
    def __init__(self, filters, bn, **kwargs):
        super(AttentionGate, self).__init__(**kwargs)
        self.filters = filters
        self.bn = bn
        self.normal = Conv2D(filters, kernel_size=3, padding='same', activation='relu', kernel_initializer='he_normal')
        self.down = Conv2D(filters, kernel_size=3, strides=2, padding='same', activation='relu', kernel_initializer='he_normal')
        self.learn = Conv2D(1, kernel_size=1, padding='same', activation='sigmoid')
        self.resample = UpSampling2D()
        self.BN = BatchNormalization()

    def call(self, X):
        X, skip_X = X
        x = self.normal(X)
        skip = self.down(skip_X)
        x = Add()([x, skip])
        x = self.learn(x)
        x = self.resample(x)
        f = Multiply()([x, skip_X])
        return self.BN(f) if self.bn else f

class DecoderBlock(Layer):
    def __init__(self, filters, rate, **kwargs):
        super(DecoderBlock, self).__init__(**kwargs)
        self.filters = filters
        self.rate = rate
        self.up = UpSampling2D()
        self.net = EncoderBlock(filters, rate, pooling=False)

    def call(self, X):
        X, skip_X = X
        x = self.up(X)
        c_ = concatenate([x, skip_X])
        x = self.net(c_)
        return x

# ------------------ Load Model ------------------
@st.cache_resource
def load_unet_model():
    return load_model("AttentionCustomUNet.h5", compile=False, custom_objects={
        'EncoderBlock': EncoderBlock,
        'AttentionGate': AttentionGate,
        'DecoderBlock': DecoderBlock
    })

model = load_unet_model()

# ------------------ LangChain Public Medical LLM ------------------
def generate_llm_report(abnormal_percentage):
    llm = HuggingFaceEndpoint(
        repo_id="mistralai/Mistral-7B-Instruct-v0.1",
        huggingfacehub_api_token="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",
        temperature=0.5,
        max_new_tokens=256
    )

    prompt = f"""
    Given a breast cancer segmentation result where the abnormal region covers {abnormal_percentage:.2f}% of the total breast area,
    write a short diagnostic report using appropriate medical terminology and recommendation.
    """
    return llm.invoke(prompt)

# ------------------ Streamlit App ------------------
st.title("🧠 Medical Scan Abnormality Segmentation + LLM Report")

uploaded_file = st.file_uploader("📤 Upload a scan image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="🖼️ Uploaded Scan", use_container_width=True)

    # Preprocessing
    image_resized = image.resize((256, 256))
    img_array = np.array(image_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array)[0]
    mask = (prediction > 0.5).astype(np.uint8).squeeze()

    # Calculate abnormality size
    abnormal_pixels = np.sum(mask)
    total_pixels = mask.size
    abnormal_percentage = (abnormal_pixels / total_pixels) * 100

    # Overlay the mask on original image (in blue)
    original_image = np.array(image_resized)
    blue_mask = np.zeros_like(original_image)
    blue_mask[..., 2] = 255

    overlayed = np.where(mask[..., None] == 1,
                         cv2.addWeighted(original_image, 0.7, blue_mask, 0.3, 0),
                         original_image)

    st.subheader("📍 Abnormal Region (Blue Overlay)")
    st.image(overlayed, use_container_width=True)
    st.markdown("🔵 **Note:** Blue regions in the image highlight detected abnormalities.")

    st.subheader("📊 Abnormality Analysis")
    st.markdown(f"- **Abnormal Pixels**: {abnormal_pixels}")
    st.markdown(f"- **Total Pixels**: {total_pixels}")
    st.markdown(f"- **Affected Area**: `{abnormal_percentage:.2f}%`")

    st.subheader("📄 LLM Diagnostic Report")
    with st.spinner("Generating medical summary using LangChain..."):
        report = generate_llm_report(abnormal_percentage)
        st.info(report)
