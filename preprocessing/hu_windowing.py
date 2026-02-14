'''
import numpy as np

def hu_window(image, center=60, width=200):
    """
    Safe HU windowing for liver CT images.

    Parameters:
        image (numpy array): Grayscale CT image (uint8 or float)
        center (int): Window center (liver ≈ 60 HU)
        width (int): Window width (liver ≈ 150–200 HU)

    Returns:
        windowed image normalized to [0, 1] (float32)
    """

    # ✅ CRITICAL FIX: convert to float FIRST
    image = image.astype(np.float32)

    lower = center - width / 2
    upper = center + width / 2

    # Clip values safely
    image = np.clip(image, lower, upper)

    # Normalize to [0, 1]
    image = (image - lower) / (upper - lower)

    return image


import numpy as np

def hu_window(image, center=60, width=200):
    """
    Safe HU windowing for liver CT images.
    """

    # ✅ CRITICAL FIX: convert to float FIRST
    image = image.astype(np.float32)

    lower = center - width / 2
    upper = center + width / 2

    # Clip values safely
    image = np.clip(image, lower, upper)

    # Normalize to [0, 1]
    image = (image - lower) / (upper - lower)

    return image
'''

import numpy as np

def hu_window(image, center=50, width=120):
    image = image.astype(np.float32)
    low = center - width / 2
    high = center + width / 2
    image = np.clip(image, low, high)
    image = (image - low) / (high - low)
    return image
