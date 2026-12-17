import os
import json
from paddleocr import PaddleOCR

# =============================
# DIRECTORIES
# =============================

INPUT_DIR = "processed_plates"

# =============================
# INITIALIZE PADDLEOCR
# =============================

print("Loading PaddleOCR...")

ocr = PaddleOCR(
    lang="en"
)

print("PaddleOCR loaded successfully!")

# =============================
# FIND IMAGES
# =============================

image_files = []

for root, dirs, files in os.walk(INPUT_DIR):

    for filename in files:

        if filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            image_files.append(
                os.path.join(root, filename)
            )

print(f"Found {len(image_files)} plate images.")

# =============================
# PROCESS IMAGES
# =============================

processed = 0

for image_path in image_files:

    filename = os.path.basename(image_path)

    print("\n=============================")
    print(f"Image: {filename}")
    print("=============================")

    try:

        result = ocr.predict(image_path)

        found_text = False

        for res in result:

            if hasattr(res, "json"):

                data = res.json

                if isinstance(data, str):
                    data = json.loads(data)

                print(data)

                found_text = True

        if not found_text:
            print("No text detected.")

        processed += 1

    except Exception as e:

        print(f"OCR error: {e}")


# =============================
# COMPLETED
# =============================

print("\n=============================")
print("OCR TEST COMPLETED")
print("=============================")

print(f"Images found: {len(image_files)}")
print(f"Images processed: {processed}")