import os
import cv2
from paddleocr import PaddleOCR


# ============================================================
# OCR-ONLY DIAGNOSTIC — FIXED
# ============================================================

CROP_DIR = "detector_crops"

# IMPORTANT:
# MKL-DNN / oneDNN is disabled because the current Paddle
# installation is throwing:
# ConvertPirAttribute2RuntimeAttribute not support
# [pir::ArrayAttribute<pir::DoubleAttribute>]
#
# This test uses PaddleOCR directly on the detector crops.

ocr = PaddleOCR(
    lang="en",
    enable_mkldnn=False
)

print("=" * 70)
print("OCR-ONLY TEST — MKLDNN DISABLED")
print("=" * 70)
print(f"Reading crops from: {CROP_DIR}")
print()


def extract_raw(result):
    try:
        data = result.json
    except Exception as e:
        return [], f"json-error: {e}"

    if isinstance(data, str):
        import json
        try:
            data = json.loads(data)
        except Exception:
            return [], "json-parse-error"

    if not isinstance(data, dict):
        return [], "result-not-dict"

    texts = data.get("rec_texts", []) or []
    scores = data.get("rec_scores", []) or []

    items = []

    for i, text in enumerate(texts):
        score = float(scores[i]) if i < len(scores) else 0.0
        items.append((str(text), score))

    return items, ""


files = sorted(
    f for f in os.listdir(CROP_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
)

if not files:
    raise FileNotFoundError(
        f"No image crops found in ./{CROP_DIR}"
    )

total = 0
with_text = 0

for filename in files:

    path = os.path.join(CROP_DIR, filename)
    image = cv2.imread(path)

    if image is None:
        print(f"[ERROR] Could not read: {filename}")
        continue

    h, w = image.shape[:2]

    try:
        results = ocr.predict(image)
    except Exception as e:
        print(
            f"[OCR ERROR] {filename} | "
            f"{w}x{h} | {e}"
        )
        continue

    total += 1
    all_items = []

    for result in results:
        items, error = extract_raw(result)

        if error:
            print(f"[RESULT ERROR] {filename} | {error}")

        all_items.extend(items)

    if all_items:
        with_text += 1

        readable = " | ".join(
            f"{text} ({score:.3f})"
            for text, score in all_items
        )

        print(
            f"[OCR] {filename} | "
            f"{w}x{h} | {readable}"
        )
    else:
        print(
            f"[NONE] {filename} | "
            f"{w}x{h} | no text"
        )

print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"Images tested: {total}")
print(f"Images with OCR text: {with_text}")
print(f"Images with no OCR text: {total - with_text}")
print("=" * 70)
