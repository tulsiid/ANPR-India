from pathlib import Path
import shutil
import random

# Paths
IMAGE_DIR = Path("dataset/images")
LABEL_DIR = Path("dataset/labels")

TRAIN_IMAGE_DIR = Path("dataset/train/images")
TRAIN_LABEL_DIR = Path("dataset/train/labels")

VAL_IMAGE_DIR = Path("dataset/val/images")
VAL_LABEL_DIR = Path("dataset/val/labels")

# Create directories if they don't exist
TRAIN_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_LABEL_DIR.mkdir(parents=True, exist_ok=True)
VAL_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
VAL_LABEL_DIR.mkdir(parents=True, exist_ok=True)

# Find images
images = list(IMAGE_DIR.glob("*.jpg"))

# Shuffle randomly
random.seed(42)
random.shuffle(images)

# 80% train, 20% validation
split_index = int(len(images) * 0.8)

train_images = images[:split_index]
val_images = images[split_index:]

print(f"Total images : {len(images)}")
print(f"Train images : {len(train_images)}")
print(f"Val images   : {len(val_images)}")

# Copy training files
for image_path in train_images:
    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    if not label_path.exists():
        print(f"WARNING: Label missing for {image_path.name}")
        continue

    shutil.copy2(image_path, TRAIN_IMAGE_DIR / image_path.name)
    shutil.copy2(label_path, TRAIN_LABEL_DIR / label_path.name)

# Copy validation files
for image_path in val_images:
    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    if not label_path.exists():
        print(f"WARNING: Label missing for {image_path.name}")
        continue

    shutil.copy2(image_path, VAL_IMAGE_DIR / image_path.name)
    shutil.copy2(label_path, VAL_LABEL_DIR / label_path.name)

print("\n========== DATASET SPLIT COMPLETE ==========")
print(f"Train images : {len(list(TRAIN_IMAGE_DIR.glob('*.jpg')))}")
print(f"Train labels : {len(list(TRAIN_LABEL_DIR.glob('*.txt')))}")
print(f"Val images   : {len(list(VAL_IMAGE_DIR.glob('*.jpg')))}")
print(f"Val labels   : {len(list(VAL_LABEL_DIR.glob('*.txt')))}")