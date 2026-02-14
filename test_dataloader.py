from torchvision.datasets import ImageFolder
from torchvision.transforms import Compose, Resize, Grayscale, ToTensor, Normalize
import torch

transform = Compose([
    Resize((224,224)),
    Grayscale(num_output_channels=1),
    ToTensor(),
    Normalize(mean=[0.5], std=[0.5])
])

dataset = ImageFolder("dataset", transform=transform)

loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=16,
    shuffle=True
)

print("Classes found:", dataset.classes)
print("Total images:", len(dataset))
