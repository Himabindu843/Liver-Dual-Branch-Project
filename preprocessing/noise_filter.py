# preprocessing/noise_filter.py
'''
import cv2
import numpy as np

def denoise(image):
    """
    Remove noise from CT image using median filtering.
    Safe for medical images.
    """

    # Ensure float32
    image = image.astype(np.float32)

    # Normalize safely
    image = image - image.min()
    if image.max() != 0:
        image = image / image.max()

    # Convert to uint8
    image_uint8 = (image * 255).astype(np.uint8)

    # Median filter (salt & pepper + CLAHE noise)
    denoised = cv2.medianBlur(image_uint8, 3)

    # Back to float
    denoised = denoised.astype(np.float32) / 255.0

    return denoised


# preprocessing/noise_filter.py

import cv2
import numpy as np

def denoise(image):
    """
    Edge-preserving denoising for CT images.
    Uses bilateral filtering (medical-grade).
    """

    # Ensure float32
    image = image.astype(np.float32)

    # Normalize to [0,1]
    image = image - image.min()
    if image.max() != 0:
        image = image / image.max()

    # Convert to uint8 for OpenCV
    image_uint8 = (image * 255).astype(np.uint8)

    # ✅ Bilateral filter (preserves edges)
    denoised = cv2.bilateralFilter(
        image_uint8,
        d=7,          # neighborhood diameter
        sigmaColor=50,
        sigmaSpace=50
    )

    # Convert back to float [0,1]
    denoised = denoised.astype(np.float32) / 255.0

    return denoised




import cv2
import numpy as np

def denoise(image):
    image = image.astype(np.float32)
    image = (image - image.min()) / (image.max() - image.min() + 1e-8)
    img_uint8 = (image * 255).astype(np.uint8)
    denoised = cv2.bilateralFilter(
        img_uint8,
        d=7,
        sigmaColor=50,
        sigmaSpace=50
    )
    return denoised.astype(np.float32) / 255.0
'''

import cv2
import numpy as np

def denoise(image):
    image = (image * 255).astype(np.uint8)
    image = cv2.bilateralFilter(image, 7, 50, 50)
    return image.astype(np.float32) / 255.0
