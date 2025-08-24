import numpy as np
from PIL import Image

def preprocess_image(image, target_size=(256, 256)):
    image = image.resize(target_size)
    image_array = np.array(image) / 255.0  # normalize
    return image_array

def postprocess_mask(mask, threshold=0.5):
    mask = (mask > threshold).astype(np.uint8) * 255
    return Image.fromarray(mask.squeeze().astype(np.uint8))
