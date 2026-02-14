# preprocessing/edge_enhance.py
'''
import cv2
import numpy as np

def edge_fusion(image, alpha=0.7):
    """
    Perform edge-aware enhancement using multi-scale edge detection.

    Parameters:
        image (numpy array): CLAHE-enhanced CT image
        alpha (float): Fusion weight (0 < alpha < 1)

    Returns:
        edge-enhanced image (numpy array)
    """

    # Sobel edge detection
    sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)

    edge_map = cv2.magnitude(sobel_x, sobel_y)

    # Normalize edge map
    if edge_map.max() != 0:
        edge_map = edge_map / edge_map.max()

    # Fuse original image with edge map
    enhanced_image = alpha * image + (1 - alpha) * edge_map

    return enhanced_image


# preprocessing/edge_enhance.py

import cv2
import numpy as np

def edge_fusion(image, alpha=0.85):
    """
    Gentle edge-aware enhancement for liver CT images.
    Preserves texture while softly enhancing lesion boundaries.
    """

    # Ensure float32
    image = image.astype(np.float32)

    # Convert to uint8 for stable edge detection
    img_uint8 = (image * 255).astype(np.uint8)

    # ---- Canny edge detection (cleaner than Sobel) ----
    edges = cv2.Canny(
        img_uint8,
        threshold1=50,
        threshold2=120
    )

    # ---- Soften edges to avoid dominance ----
    edges = cv2.GaussianBlur(edges, (5, 5), 0)

    # Normalize edges to [0,1]
    edges = edges.astype(np.float32) / 255.0

    # ---- Gentle fusion ----
    enhanced = alpha * image + (1 - alpha) * edges

    # Normalize output
    enhanced = enhanced - enhanced.min()
    if enhanced.max() != 0:
        enhanced = enhanced / enhanced.max()

    return enhanced
'''

import cv2
import numpy as np

def edge_fusion(image, alpha=0.7):
    sobelx = cv2.Sobel(image, cv2.CV_32F, 1, 0)
    sobely = cv2.Sobel(image, cv2.CV_32F, 0, 1)
    edge = cv2.magnitude(sobelx, sobely)
    edge = edge / (edge.max() + 1e-6)
    fused = alpha * image + (1 - alpha) * edge
    return fused
