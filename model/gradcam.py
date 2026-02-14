# model/gradcam.py
'''

import cv2
import numpy as np

def generate_gradcam(image):
    """
    Generate a Grad-CAM-like heatmap (conceptual visualization).

    Parameters:
        image (numpy array): Edge-enhanced CT image

    Returns:
        heatmap (numpy array): Color heatmap highlighting important regions
    """

    image_uint8 = (image * 255).astype(np.uint8)

    heatmap = cv2.applyColorMap(
        image_uint8,
        cv2.COLORMAP_JET
    )

    return heatmap
'''
'''
import torch
import cv2
import numpy as np

def gradcam(model, image, class_idx):
    model.eval()
    gradients = []
    activations = []

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    def forward_hook(module, inp, out):
        activations.append(out)

    layer = model.features[-1]
    layer.register_forward_hook(forward_hook)
    layer.register_backward_hook(backward_hook)

    output = model(image)
    model.zero_grad()
    output[0,class_idx].backward()

    grad = gradients[0].mean(dim=(1,2))
    act = activations[0][0]
    cam = torch.sum(grad[:,None,None] * act, dim=0)
    cam = cam.clamp(min=0)
    cam = cam / cam.max()
    cam = cam.cpu().numpy()
    cam = cv2.resize(cam, (224,224))
    return cam
'''

import torch
import cv2
import numpy as np

def generate_gradcam(model, tex_input, edg_input, class_idx):

    gradients = []
    activations = []

    def forward_hook(module, inp, out):
        activations.append(out)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    # last conv layer of texture branch
    layer = model.texture_net.layer4[-1].conv2
    layer.register_forward_hook(forward_hook)
    layer.register_backward_hook(backward_hook)

    output = model(tex_input, edg_input)
    model.zero_grad()
    output[0, class_idx].backward()

    grad = gradients[0].mean(dim=(2,3), keepdim=True)
    act = activations[0]

    cam = (grad * act).sum(dim=1).squeeze()
    cam = torch.clamp(cam, min=0)
    cam = cam / cam.max()

    cam = cam.cpu().numpy()
    cam = cv2.resize(cam, (224,224))

    return cam
