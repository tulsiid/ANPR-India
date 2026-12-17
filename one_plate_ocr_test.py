import cv2
import os
import time
from paddleocr import PaddleOCR


# ============================================================
# ONE-PLATE OCR TEST
# ============================================================

IMAGE_PATH = r"detector_crops\frame_000060_det_02_conf_0.95_116x94.jpg"

if not os.path.exists(IMAGE_PATH):
    raise FileNotFoundError(
        f"Could not find:\n{IMAGE_PATH}\n\n"
        "Make sure you are running this from the ANPR_India folder."
    )

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise RuntimeError("OpenCV could not read the image.")

h, w = image.shape[:2]

print("=" * 70)
print("ONE-PLATE OCR TEST")
print("=" * 70)
print(f"Original image: {w}x{h}")

# Upscale the detector crop.
# We are NOT doing thresholding/CLAHE/sharpening yet.
upscaled = cv2.resize(
    image,
    None,
    fx=4,
    fy=4,
    interpolation=cv2.INTER_CUBIC
)

uh, uw = upscaled.shape[:2]

print(f"Upscaled image: {uw}x{uh}")
print()
print("Loading PaddleOCR...")

ocr = PaddleOCR(
    lang="en",
    enable_mkldnn=False,

    # This is a plate crop, not a document.
    # Disable unnecessary document/orientation stages.
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)

print("PaddleOCR loaded.")
print()
print("Running OCR...")
print()

start = time.perf_counter()

try:
    results = ocr.predict(upscaled)
except Exception as e:
    print("OCR CRASHED:")
    print(repr(e))
    raise

elapsed = time.perf_counter() - start

print(f"OCR time: {elapsed:.3f} seconds")
print()
print("=" * 70)
print("RAW PADDLEOCR RESULT")
print("=" * 70)

found = False

for result in results:

    print("\n--- Result object ---")

    try:
        print(result.json)
    except Exception as e:
        print("Could not read result.json:", repr(e))
        print(result)

    try:
        data = result.json

        if isinstance(data, str):
            import json
            data = json.loads(data)

        texts = data.get("rec_texts", []) or []
        scores = data.get("rec_scores", []) or []

        if texts:
            found = True

            print("\nDetected text:")
            for i, text in enumerate(texts):
                score = scores[i] if i < len(scores) else None
                print(f"  {i}: {text!r}  score={score}")

    except Exception as e:
        print("Could not extract rec_texts:", repr(e))


print()
print("=" * 70)

if found:
    print("SUCCESS: PaddleOCR detected text.")
else:
    print("NO TEXT DETECTED.")
    print()
    print("This means the failure is inside PaddleOCR's")
    print("text detection/recognition stage, not the ANPR detector.")

print("=" * 70)
