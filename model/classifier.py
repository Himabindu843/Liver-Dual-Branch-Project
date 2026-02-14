

'''
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

# =========================
# CONFIG
# =========================
NUM_CLASSES = 8
CLASS_NAMES = [
    "Angiosarcoma",
    "Benign",
    "Cholangiocarcinoma",
    "HCC",
    "Healthy",
    "Hemangioma",
    "Malignant",
    "Metastatic"
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "model/liver_efficientnet_b3_best.pth"

# =========================
# LOAD MODEL
# =========================
def load_model():
    model = models.efficientnet_b3(weights=None)

    num_ftrs = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_ftrs, NUM_CLASSES)
    )

    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)

    model = model.to(DEVICE)
    model.eval()
    return model


model = load_model()

# =========================
# IMAGE TRANSFORM
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================
# PREDICTION FUNCTION
# =========================
def predict(image: np.ndarray):
    """
    image: grayscale or RGB image as numpy array
    returns: predicted class + confidence
    """

    if image.ndim == 2:  # grayscale
        image = Image.fromarray(image).convert("L")
    else:
        image = Image.fromarray(image).convert("RGB")

    img_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)[0]

    pred_idx = torch.argmax(probs).item()
    confidence = probs[pred_idx].item() * 100

    return {
        "class": CLASS_NAMES[pred_idx],
        "confidence": confidence,
        "probabilities": probs.cpu().numpy()
    }
'''
'''
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

# =====================================================
# CONFIG
# =====================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "Angiosarcoma",
    "Benign",
    "Cholangiocarcinoma",
    "HCC",
    "Healthy",
    "Hemangioma",
    "Malignant",
    "Metastatic"
]

NUM_CLASSES = 8
MODEL_PATH = "liver_efficientnet_b3_best.pth"

# =====================================================
# LOAD MODEL
# =====================================================
@torch.no_grad()
def load_model():
    model = models.efficientnet_b3(weights=None)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        NUM_CLASSES
    )
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


model = load_model()

# =====================================================
# TRANSFORMS (MATCH TRAINING)
# =====================================================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =====================================================
# PREDICTION FUNCTION
# =====================================================
def predict(image_np):
    """
    image_np: numpy array (H, W), grayscale CT image
    """
    image_tensor = transform(image_np).unsqueeze(0).to(DEVICE)

    outputs = model(image_tensor)
    probs = torch.softmax(outputs, dim=1)[0]

    pred_idx = torch.argmax(probs).item()
    confidence = probs[pred_idx].item() * 100.0

    return {
        "class": CLASS_NAMES[pred_idx],
        "confidence": confidence,
        "probs": probs.detach().cpu().numpy()
    }
'''

'''
# model/classifier.py

import torch
import torch.nn as nn
from torchvision import models
import numpy as np

# =========================
# CONFIG
# =========================
NUM_CLASSES = 8

CLASS_NAMES = [
    "Angiosarcoma",
    "Benign",
    "Cholangiocarcinoma",
    "HCC",
    "Healthy",
    "Hemangioma",
    "Malignant",
    "Metastatic"
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "model/liver_efficientnet_b3_best.pth"

# =========================
# LOAD MODEL
# =========================
def load_model():
    model = models.efficientnet_b3(weights="IMAGENET1K_V1")
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)
    return model



model = load_model()

# =========================
# PREDICTION FUNCTION
# =========================
def predict(image: np.ndarray):
    """
    image: PREPROCESSED image (output of edge_fusion)
           shape: (224, 224), float32 in [0,1]
    """

    # 🔒 Ensure correct dtype & range
    image = image.astype(np.float32)
    image = image - image.min()
    if image.max() != 0:
        image = image / image.max()

    # Convert to tensor → shape [1, 3, H, W]
    img_tensor = torch.tensor(image).unsqueeze(0).unsqueeze(0)
    img_tensor = img_tensor.repeat(1, 3, 1, 1)   # grayscale → 3 channels
    img_tensor = img_tensor.to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)[0]

    pred_idx = torch.argmax(probs).item()
    confidence = probs[pred_idx].item() * 100

    return {
        "class": CLASS_NAMES[pred_idx],
        "confidence": confidence,
        "probabilities": probs.cpu().numpy()
    }
'''

import torch
import cv2
import numpy as np
from preprocessing.pipeline import texture_pipeline, edge_pipeline
from model.dual_resnet import DualBranchResNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ckpt = torch.load("model/dual_resnet_model.pth", map_location=DEVICE)
CLASSES = ckpt["classes"]

model = DualBranchResNet(num_classes=len(CLASSES))
model.load_state_dict(ckpt["model"])
model.to(DEVICE)
model.eval()

def predict(image):

    tex = texture_pipeline(image)
    edg = edge_pipeline(image)

    tex = torch.tensor(tex.copy(), dtype=torch.float32)
    edg = torch.tensor(edg.copy(), dtype=torch.float32)

    tex = tex.unsqueeze(0).unsqueeze(0).repeat(1,3,1,1).to(DEVICE)
    edg = edg.unsqueeze(0).unsqueeze(0).repeat(1,3,1,1).to(DEVICE)

    with torch.no_grad():
        probs = torch.softmax(model(tex, edg), dim=1)[0]

    idx = torch.argmax(probs).item()
    confidence = float(probs[idx] * 100)

    return CLASSES[idx], confidence, probs.cpu().numpy()
