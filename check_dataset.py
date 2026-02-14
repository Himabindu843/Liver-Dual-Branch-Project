import cv2
import os

root = "dataset/train"
bad = 0

for cls in os.listdir(root):
    folder = os.path.join(root, cls)
    for f in os.listdir(folder):
        path = os.path.join(folder, f)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print("❌ BAD:", path)
            bad += 1

print("Total bad images:", bad)
