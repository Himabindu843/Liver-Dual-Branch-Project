# train.py
'''
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# ==============================
# CONFIGURATION
# ==============================
DATASET_DIR = "dataset"
NUM_CLASSES = 8
BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 0.0001
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==============================
# TRANSFORMS
# ==============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ==============================
# DATASET & LOADER
# ==============================
dataset = datasets.ImageFolder(DATASET_DIR, transform=transform)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

print("Classes:", dataset.classes)

# ==============================
# MODEL: EfficientNetB3
# ==============================
model = models.efficientnet_b3(weights="IMAGENET1K_V1")
model.classifier[1] = nn.Linear(1536, NUM_CLASSES)
model = model.to(DEVICE)

# ==============================
# LOSS & OPTIMIZER
# ==============================
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==============================
# TRAINING LOOP
# ==============================
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {running_loss:.4f}")

# ==============================
# SAVE MODEL
# ==============================
torch.save(model.state_dict(), "liver_efficientnet_b3.pth")
print("Training complete. Model saved as liver_efficientnet_b3.pth")
'''

'''
import torch
import torch.nn as nn
from torchvision import models
from torch.utils.data import Dataset, DataLoader
import cv2, os, numpy as np
from preprocessing.pipeline import preprocess

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class LiverDataset(Dataset):
    def __init__(self, root):
        self.samples = []
        self.classes = sorted(os.listdir(root))
        for i, c in enumerate(self.classes):
            for f in os.listdir(os.path.join(root, c)):
                if f.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.samples.append((os.path.join(root, c, f), i))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(path)

        img = preprocess(img)

        if np.random.rand() > 0.5:
            img = np.fliplr(img)
        if np.random.rand() > 0.5:
            img = np.flipud(img)

        img = torch.tensor(img.copy(), dtype=torch.float32)
        img = img.unsqueeze(0).repeat(3, 1, 1)
        return img, label


# ===============================
# 🔴 WINDOWS ENTRY POINT
# ===============================
if __name__ == "__main__":

    CLASSES = sorted(os.listdir("dataset/train"))

    train_ds = LiverDataset("dataset/train")
    val_ds   = LiverDataset("dataset/val")

    train_loader = DataLoader(
        train_ds,
        batch_size=8,
        shuffle=True,
        num_workers=2,      # ✅ now SAFE
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=8,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    model = models.efficientnet_b0(weights="IMAGENET1K_V1")

    # 🔒 freeze backbone
    for p in model.features.parameters():
        p.requires_grad = False

    model.classifier[1] = nn.Linear(1280, len(CLASSES))
    model.to(DEVICE)

    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)

    EPOCHS = 15

    for epoch in range(EPOCHS):
        model.train()
        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(DEVICE), y.to(DEVICE)

            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

            if i % 20 == 0:
                print(f"Epoch {epoch+1} | Batch {i} | Loss {loss.item():.3f}")

        # ✅ validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                preds = model(x).argmax(1)
                correct += (preds == y).sum().item()
                total += y.size(0)

        acc = 100 * correct / total
        print(f"✅ Epoch {epoch+1} Validation Accuracy: {acc:.2f}%")

    os.makedirs("model", exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "classes": CLASSES},
        "model/liver_model.pth"
    )

    print("🎉 TRAINING COMPLETED SUCCESSFULLY")
'''

import torch, cv2, os, numpy as np
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from preprocessing.pipeline import texture_pipeline, edge_pipeline
from model.dual_resnet import DualBranchResNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = sorted(os.listdir("dataset/train"))

class LiverDataset(Dataset):
    def __init__(self, root):
        self.samples = []
        self.classes = sorted(os.listdir(root))
        for i,c in enumerate(self.classes):
            for f in os.listdir(os.path.join(root,c)):
                if f.lower().endswith((".png",".jpg",".jpeg")):
                    self.samples.append((os.path.join(root,c,f), i))

    def __len__(self): 
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return self.__getitem__((idx+1) % len(self))

        tex = texture_pipeline(img)
        edg = edge_pipeline(img)

        # augmentation
        if np.random.rand() > 0.5:
            tex = np.fliplr(tex)
            edg = np.fliplr(edg)

        tex = torch.tensor(tex.copy()).unsqueeze(0).repeat(3,1,1)
        edg = torch.tensor(edg.copy()).unsqueeze(0).repeat(3,1,1)

        return tex, edg, label


if __name__ == "__main__":

    train_ds = LiverDataset("dataset/train")
    val_ds   = LiverDataset("dataset/val")

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=2)
    val_loader   = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=2)

    model = DualBranchResNet(num_classes=len(CLASSES)).to(DEVICE)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=3e-4)

    EPOCHS = 4   # 🔥 < 30 minutes total

    for epoch in range(EPOCHS):
        model.train()
        for i,(t,e,y) in enumerate(train_loader):
            t,e,y = t.to(DEVICE), e.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            out = model(t,e)
            loss = loss_fn(out,y)
            loss.backward()
            optimizer.step()

            if i % 50 == 0:
                print(f"Epoch {epoch+1} | Batch {i} | Loss {loss.item():.3f}")

        # validation
        model.eval()
        correct,total = 0,0
        with torch.no_grad():
            for t,e,y in val_loader:
                t,e,y = t.to(DEVICE), e.to(DEVICE), y.to(DEVICE)
                pred = model(t,e).argmax(1)
                correct += (pred==y).sum().item()
                total += y.size(0)

        acc = 100 * correct / total
        print(f"✅ Epoch {epoch+1} Validation Accuracy: {acc:.2f}%")

    os.makedirs("model", exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "classes": CLASSES},
        "model/dual_resnet_model.pth"
    )

    print("🎉 TRAINING FINISHED")
