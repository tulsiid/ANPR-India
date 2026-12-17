import os
import re
from paddleocr import PaddleOCR


# =============================
# CONFIGURATION
# =============================

INPUT_DIR = "processed_plates"

# =============================
# OCR
# =============================

print("Loading PaddleOCR...")

ocr = PaddleOCR(
    lang="en",
    enable_mkldnn=False
)

print("PaddleOCR loaded successfully!\n")


# =============================
# FIND IMAGES
# =============================

files = [
    f for f in os.listdir(INPUT_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

files.sort()

print(f"Total images found: {len(files)}")
print("Starting OCR...\n")


# =============================
# OCR PROCESSING
# =============================

processed = 0

for filename in files:

    image_path = os.path.join(INPUT_DIR, filename)

    try:

        results = ocr.predict(image_path)

        # PaddleOCR returns a list
        result = results[0]

        texts = result.get("rec_texts", [])
        scores = result.get("rec_scores", [])

        print("=" * 60)
        print(f"IMAGE: {filename}")

        if not texts:
            print("TEXT: No text detected")
            continue

        for text, score in zip(texts, scores):

            # Clean OCR text
            cleaned = re.sub(
                r"[^A-Z0-9]",
                "",
                text.upper()
            )

            print(f"RAW:     {text}")
            print(f"CLEANED: {cleaned}")
            print(f"SCORE:   {score:.3f}")

        processed += 1

    except Exception as e:

        print("=" * 60)
        print(f"IMAGE: {filename}")
        print(f"OCR ERROR: {e}")


# =============================
# COMPLETED
# =============================

print("\n")
print("=" * 60)
print("OCR TEST COMPLETED")
print("=" * 60)

print(f"Images found: {len(files)}")
print(f"Images processed: {processed}")