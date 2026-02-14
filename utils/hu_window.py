import numpy as np

def hu_window(image, center=60, width=120):
    image = image.astype(np.float32)
    lower = center - width / 2
    upper = center + width / 2
    image = np.clip(image, lower, upper)
    image = (image - lower) / (upper - lower)
    return np.clip(image, 0, 1)
