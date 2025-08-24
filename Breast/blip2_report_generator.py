from transformers import Blip2Processor, Blip2ForConditionalGeneration
from PIL import Image as PILImage
import torch
import streamlit as st

@st.cache_resource
def load_blip2():
    processor = Blip2Processor.from_pretrained("Salesforce/blip2-flan-t5-xl")
    model = Blip2ForConditionalGeneration.from_pretrained(
        "Salesforce/blip2-flan-t5-xl",
        device_map="auto",
        torch_dtype=torch.float16
    )
    return processor, model

def generate_medical_report(image_path, abnormal_percentage):
    processor, model = load_blip2()
    image = PILImage.open(image_path).convert("RGB")

    prompt = f"""This image shows a breast cancer scan with segmented abnormal regions.
    The abnormality covers approximately {abnormal_percentage:.2f}% of the tissue.
    Generate a diagnostic medical report based on this scan."""

    inputs = processor(images=image, text=prompt, return_tensors="pt").to("cuda")
    out = model.generate(**inputs, max_new_tokens=256)
    report = processor.decode(out[0], skip_special_tokens=True)
    return report
