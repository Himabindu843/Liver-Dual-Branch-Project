# preprocessing/clahe.py
'''
import cv2
import numpy as np

def apply_clahe(image):
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).

    Parameters:
        image (numpy array): Denoised CT image

    Returns:
        contrast-enhanced image (numpy array)
    """
    image_uint8 = (image * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(image_uint8)
    return enhanced / 255.0

# preprocessing/clahe.py

import cv2
import numpy as np

def apply_clahe(image):
    """
    Medically correct CLAHE for liver CT images.
    Enhances local contrast WITHOUT amplifying noise.
    """

    # Ensure float32
    image = image.astype(np.float32)

    # Normalize safely to [0,1]
    image = image - image.min()
    if image.max() != 0:
        image = image / image.max()

    # Convert to uint8
    image_uint8 = (image * 255).astype(np.uint8)

    # ✅ CT-OPTIMIZED CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=1.2,          # lower = less noise
        tileGridSize=(16, 16)   # larger tiles = smoother enhancement
    )

    enhanced = clahe.apply(image_uint8)

    # Convert back to float
    enhanced = enhanced.astype(np.float32) / 255.0

    return enhanced
'''





import cv2
import numpy as np

def apply_clahe(image):
    image = (image * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(16,16))
    image = clahe.apply(image)
    return image.astype(np.float32) / 255.0

