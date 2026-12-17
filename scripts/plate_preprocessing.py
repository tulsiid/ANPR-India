import cv2
import os

# =============================
# INPUT / OUTPUT DIRECTORIES
# =============================

INPUT_DIR = "plate_crops"
OUTPUT_DIR = "processed_plates"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================
# PROCESS ALL CROPPED PLATES
# =============================

count = 0

for filename in os.listdir(INPUT_DIR):

    # Only process image files
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    input_path = os.path.join(INPUT_DIR, filename)

    # Read plate image
    image = cv2.imread(input_path)

    if image is None:
        print(f"Could not read: {filename}")
        continue


    # =============================
    # 1. UPSCALE
    # =============================

    height, width = image.shape[:2]

    image = cv2.resize(
        image,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )


    # =============================
    # 2. GRAYSCALE
    # =============================

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )


    # =============================
    # 3. DENOISING
    # =============================

    denoised = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )


    # =============================
    # 4. CONTRAST ENHANCEMENT
    # =============================

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(denoised)


    # =============================
    # 5. ADAPTIVE THRESHOLD
    # =============================

    processed = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )


    # =============================
    # SAVE PROCESSED IMAGE
    # =============================

    output_path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    cv2.imwrite(
        output_path,
        processed
    )

    count += 1

    print(f"Processed: {filename}")


print("\n=============================")
print("PREPROCESSING COMPLETED")
print("=============================")
print(f"Total images processed: {count}")
print(f"Output directory: {OUTPUT_DIR}")