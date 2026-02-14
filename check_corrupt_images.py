from PIL import Image
import os

dataset_path = "dataset"

bad_images = []

for root, dirs, files in os.walk(dataset_path):
    for file in files:
        if file.lower().endswith((".png", ".jpg", ".jpeg")):
            path = os.path.join(root, file)
            try:
                img = Image.open(path)
                img.verify()
            except Exception:
                bad_images.append(path)

print("Corrupted images found:", len(bad_images))
for img in bad_images:
    print(img)
