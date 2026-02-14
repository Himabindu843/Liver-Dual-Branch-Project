'''import cv2
from preprocessing.hu_windowing import hu_window
from preprocessing.noise_filter import denoise
from preprocessing.clahe import apply_clahe
from preprocessing.edge_enhance import edge_fusion

def preprocess(image):
    image = cv2.resize(image, (224,224))
    image = hu_window(image)
    image = denoise(image)
    image = apply_clahe(image)
    image = edge_fusion(image)
    return image
'''

import cv2
from preprocessing.hu_windowing import hu_window
from preprocessing.noise_filter import denoise
from preprocessing.clahe import apply_clahe
from preprocessing.edge_enhance import edge_fusion

def texture_pipeline(img):
    img = cv2.resize(img, (224,224))
    img = hu_window(img)
    img = denoise(img)
    img = apply_clahe(img)
    return img

def edge_pipeline(img):
    img = cv2.resize(img, (224,224))
    img = hu_window(img)
    img = edge_fusion(img, alpha=0.7)
    return img
