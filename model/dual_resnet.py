import torch
import torch.nn as nn
from torchvision import models

class DualBranchResNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        # Texture branch
        self.texture_net = models.resnet18(weights="IMAGENET1K_V1")
        self.texture_net.fc = nn.Identity()

        # Edge branch
        self.edge_net = models.resnet18(weights="IMAGENET1K_V1")
        self.edge_net.fc = nn.Identity()

        # 🔒 freeze backbones (FAST training)
        for p in self.texture_net.parameters():
            p.requires_grad = False
        for p in self.edge_net.parameters():
            p.requires_grad = False

        # Fusion classifier
        self.classifier = nn.Sequential(
            nn.Linear(512 * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x_texture, x_edge):
        f1 = self.texture_net(x_texture)
        f2 = self.edge_net(x_edge)
        fused = torch.cat([f1, f2], dim=1)
        return self.classifier(fused)
