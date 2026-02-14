import cv2
import numpy as np

def post_denoise(image):
    """
    Light denoising after CLAHE to suppress amplified noise
    while preserving edges.
    """

    image = image.astype(np.float32)

    # Convert to uint8
    img_uint8 = (image * 255).astype(np.uint8)

    # Median filter (very effective for CLAHE noise)
    filtered = cv2.medianBlur(img_uint8, 3)

    # Back to float
    filtered = filtered.astype(np.float32) / 255.0

    return filtered
