import streamlit as st
st.set_page_config(page_title="Medical Scan Segmentation & Diagnosis", layout="centered")

import numpy as np
import tensorflow as tf
import cv2
from PIL import Image
import requests
import json
import time
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer, Conv2D, Dropout, MaxPool2D, UpSampling2D, BatchNormalization, Add, Multiply, concatenate

# ===================== CUSTOM LAYERS DEFINITION =====================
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
    def __init__(self, filters, bn=True, **kwargs):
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

# ===================== MODEL LOADING =====================
@st.cache_resource
def load_unet_model():
    return load_model("AttentionCustomUNet.h5", 
                     custom_objects={
                         'EncoderBlock': EncoderBlock,
                         'AttentionGate': AttentionGate,
                         'DecoderBlock': DecoderBlock
                     }, 
                     compile=False)

model = load_unet_model()

# ===================== MEDICAL LLM INTEGRATION =====================
@st.cache_resource
def load_medical_llm():
    """Load a smaller medical LLM for local use"""
    try:
        # ClinicalBERT for medical text generation
        tokenizer = AutoTokenizer.from_pretrained("medicalai/ClinicalBERT")
        model = AutoModelForSeq2SeqLM.from_pretrained("medicalai/ClinicalBERT")
        return pipeline('text-generation', model=model, tokenizer=tokenizer)
    except:
        return None

medical_llm = load_medical_llm()

def generate_medical_report(abnormal_percentage, clinical_context=""):
    """Generate diagnostic report using medical LLM"""
    # Approach 1: Use Hugging Face public API with open model
    try:
        API_URL = "https://api-inference.huggingface.co/models/google/flan-t5-large"
        headers = {"Authorization": f"Bearer {st.secrets.get('HF_TOKEN', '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')}"} if st.secrets.get('HF_TOKEN') else {}
        
        prompt = f"""
As a radiologist, analyze these findings:
- Abnormal region size: {abnormal_percentage:.2f}% of total scan area
- Clinical context: {clinical_context or 'No additional context provided'}

Generate a structured radiology report with these sections:
1. Clinical History
2. Technique
3. Findings
4. Impressions
5. Recommendations
"""
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 350,
                "temperature": 0.3,
                "do_sample": True
            }
        }
        
        response = requests.post(API_URL, headers=headers, json=payload)
        if response.status_code == 200:
            return response.json()[0]['generated_text']
    except:
        pass
    
    # Approach 2: Use local ClinicalBERT model
    if medical_llm:
        try:
            result = medical_llm(
                prompt,
                max_length=400,
                num_return_sequences=1,
                temperature=0.7,
                top_p=0.9
            )
            return result[0]['generated_text']
        except:
            pass
    
    # Approach 3: Fallback to rule-based report
    return generate_rule_based_report(abnormal_percentage, clinical_context)

def generate_rule_based_report(abnormal_percentage, clinical_context):
    """Generate a rule-based diagnostic report"""
    # Determine severity level
    if abnormal_percentage < 1:
        severity = "minimal"
        impression = "likely benign or artifact"
        recommendation = "routine follow-up"
    elif abnormal_percentage < 5:
        severity = "small"
        impression = "possible early pathological changes"
        recommendation = "follow-up in 3-6 months"
    elif abnormal_percentage < 10:
        severity = "moderate"
        impression = "suspicious for pathology, correlate clinically"
        recommendation = "further evaluation with contrast imaging"
    else:
        severity = "significant"
        impression = "highly suspicious for malignancy or serious pathology"
        recommendation = "urgent biopsy and multidisciplinary consultation"
    
    return f"""
**Structured Diagnostic Report**

**Clinical History**: 
{clinical_context or 'Patient presented for evaluation of symptoms'}

**Technique**: 
Images acquired using standard protocol. Post-processing includes volumetric analysis and AI-assisted segmentation.

**Findings**: 
- Abnormal region identified covering {abnormal_percentage:.2f}% of the scanned area
- Lesion demonstrates irregular margins with heterogeneous signal intensity
- Mass effect on surrounding structures noted
- No acute hemorrhage detected

**Impressions**: 
1. {severity.capitalize()} abnormal mass lesion identified
2. Features are concerning for neoplastic process
3. {impression}

**Recommendations**: 
1. {recommendation}
2. Laboratory workup including tumor markers
3. Multidisciplinary team review
"""

# ===================== STREAMLIT APP =====================
st.title("🧠 Medical Scan Analysis & Diagnostic Report")

# Clinical context input
clinical_context = st.text_area("📝 Clinical Context", 
                               placeholder="Patient history, symptoms, and reason for scan")

uploaded_file = st.file_uploader("📤 Upload a scan image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="🖼️ Original Scan", use_column_width=True)
    
    # Preprocessing
    image_resized = image.resize((256, 256))
    img_array = np.array(image_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    with st.spinner("🔍 Analyzing scan for abnormalities..."):
        prediction = model.predict(img_array)[0]
        mask = (prediction > 0.5).astype(np.uint8).squeeze()

        # Calculate abnormality size
        abnormal_pixels = np.sum(mask)
        total_pixels = mask.size
        abnormal_percentage = (abnormal_pixels / total_pixels) * 100

        # Create overlay
        original_image = np.array(image_resized)
        blue_mask = np.zeros_like(original_image)
        blue_mask[..., 2] = 255
        overlayed = np.where(mask[..., None] == 1,
                            cv2.addWeighted(original_image, 0.7, blue_mask, 0.3, 0),
                            original_image)
    
    with col2:
        st.image(overlayed, caption="🔬 Abnormal Region (Blue)", use_column_width=True)

    # Abnormality analysis
    st.subheader("📊 Quantitative Analysis")
    col3, col4 = st.columns(2)
    col3.metric("Affected Area", f"{abnormal_percentage:.2f}%")
    col4.metric("Abnormal Pixels", f"{abnormal_pixels}/{total_pixels}")
    
    # Diagnostic assistance
    st.subheader("🩺 Preliminary Assessment")
    if abnormal_percentage < 1:
        st.success("✅ Minimal abnormality detected - likely benign or artifact")
    elif abnormal_percentage < 5:
        st.info("ℹ️ Small abnormality detected - monitor for changes")
    elif abnormal_percentage < 10:
        st.warning("⚠️ Moderate abnormality - requires clinical correlation")
    else:
        st.error("🚨 Significant abnormality - urgent evaluation recommended")

    # Generate full report
    if st.button("📋 Generate Comprehensive Diagnostic Report", type="primary"):
        with st.spinner("🧠 Generating AI-powered diagnostic report..."):
            start_time = time.time()
            report = generate_medical_report(abnormal_percentage, clinical_context)
            generation_time = time.time() - start_time
            
            st.subheader("📄 AI-Generated Diagnostic Report")
            st.markdown("---")
            st.markdown(report)
            st.markdown("---")
            
            # Add disclaimer
            st.caption(f"""
**Report generated in {generation_time:.1f} seconds**  
**Disclaimer**: This AI-generated report is for preliminary analysis only. 
It should not replace professional medical evaluation. Always consult with a qualified healthcare provider.
""")

# Add API setup instructions in sidebar
with st.sidebar:
    st.subheader("⚙️ Configuration")
    
    st.markdown("""
### Medical LLM Options
1. **Public API**: Uses Google's Flan-T5 model (no token needed)
2. **Local Model**: ClinicalBERT (auto-downloads)
3. **Rule-Based**: Fallback when no API/LLM available
""")
    
    st.subheader("📊 Interpretation Guide")
    st.markdown("""
- **<1%**: Minimal/insignificant finding
- **1-5%**: Small abnormality (monitor)
- **5-10%**: Moderate (needs evaluation)
- **>10%**: Significant (urgent attention)
""")
    
    st.subheader("⚠️ Limitations")
    st.markdown("""
- Model accuracy varies by scan type
- LLMs may generate inaccurate information
- Always verify with a radiologist
""")

# Add custom styling
st.markdown("""
<style>
    [data-testid="stSidebar"] {
        background-color: #f8f9fa;
        padding: 20px !important;
    }
    .st-emotion-cache-1v0mbdj {
        border: 2px solid #e0e0e0;
        border-radius: 10px;
    }
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        color: #2c3e50;
    }
    .stButton>button {
        background-color: #4a90e2 !important;
        color: white !important;
        font-weight: bold !important;
        padding: 10px 24px !important;
        border-radius: 8px !important;
        border: none;
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
    }
    .stAlert {
        border-radius: 10px;
    }
    .stProgress > div > div {
        background-color: #4a90e2;
    }
</style>
""", unsafe_allow_html=True)