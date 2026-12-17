import os
import re
import json
from collections import defaultdict, Counter

from paddleocr import PaddleOCR


# ============================================
# DIRECTORIES
# ============================================

INPUT_DIR = "processed_plates"
OUTPUT_FILE = "ocr_results.json"


# ============================================
# INITIALIZE OCR
# ============================================

print("Loading PaddleOCR...")

ocr = PaddleOCR(
    lang="en",
    enable_mkldnn=False
)

print("PaddleOCR loaded successfully!")


# ============================================
# CLEAN PLATE TEXT
# ============================================

def clean_plate(text):

    if not text:
        return ""

    # Convert to uppercase
    text = text.upper()

    # Remove spaces and common punctuation
    text = re.sub(r"[^A-Z0-9]", "", text)

    return text


# ============================================
# EXTRACT VEHICLE ID
# ============================================

def extract_vehicle_id(filename):

    # Example:
    # plate_12_frame_244.jpg
    #
    #              ↓
    # vehicle ID = 12

    match = re.search(
        r"plate_(-?\d+)_frame_\d+",
        filename
    )

    if match:
        return int(match.group(1))

    return None


# ============================================
# FIND IMAGES
# ============================================

image_files = []

for root, dirs, files in os.walk(INPUT_DIR):

    for filename in files:

        if filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):

            image_files.append(
                os.path.join(root, filename)
            )


print(f"Found {len(image_files)} images.")


# ============================================
# OCR RESULTS
# ============================================

all_results = []

processed = 0


# ============================================
# PROCESS IMAGES
# ============================================

for image_path in image_files:

    filename = os.path.basename(image_path)

    vehicle_id = extract_vehicle_id(filename)

    print("\n============================================")
    print(f"IMAGE: {filename}")
    print(f"VEHICLE ID: {vehicle_id}")
    print("============================================")

    try:

        result = ocr.predict(image_path)

        image_found_text = False

        for res in result:

            if not hasattr(res, "json"):
                continue

            data = res.json

            if isinstance(data, str):
                data = json.loads(data)

            rec_texts = data.get("rec_texts", [])
            rec_scores = data.get("rec_scores", [])

            for text, score in zip(
                rec_texts,
                rec_scores
            ):

                cleaned = clean_plate(text)

                print(
                    f"RAW:     {text}"
                )

                print(
                    f"CLEANED: {cleaned}"
                )

                print(
                    f"SCORE:   {score:.3f}"
                )

                if cleaned:

                    all_results.append({
                        "vehicle_id": vehicle_id,
                        "image": filename,
                        "raw_text": text,
                        "plate": cleaned,
                        "score": float(score)
                    })

                    image_found_text = True

        if not image_found_text:
            print("TEXT: No text detected")

        processed += 1

    except Exception as e:

        print(f"OCR error: {e}")


# ============================================
# SAVE RAW OCR RESULTS
# ============================================

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        all_results,
        f,
        indent=4
    )


# ============================================
# VEHICLE-LEVEL CONSENSUS
# ============================================

vehicle_results = defaultdict(list)

for result in all_results:

    vehicle_id = result["vehicle_id"]

    if vehicle_id is not None:

        vehicle_results[vehicle_id].append(
            result
        )


print("\n\n")
print("============================================")
print("VEHICLE LEVEL OCR CONSENSUS")
print("============================================")


final_results = {}


for vehicle_id, results in vehicle_results.items():

    # Ignore very low-confidence OCR
    reliable = [
        r for r in results
        if r["score"] >= 0.70
    ]

    if not reliable:

        print(
            f"Vehicle {vehicle_id}: "
            "NO RELIABLE PLATE"
        )

        continue


    # Count how many times each plate appeared
    plate_counts = Counter(
        r["plate"]
        for r in reliable
    )


    # Most frequently detected plate
    most_common = plate_counts.most_common()


    best_plate = most_common[0][0]

    frequency = most_common[0][1]


    # Average confidence for the selected plate
    selected_scores = [
        r["score"]
        for r in reliable
        if r["plate"] == best_plate
    ]

    average_score = (
        sum(selected_scores)
        / len(selected_scores)
    )


    final_results[str(vehicle_id)] = {

        "plate": best_plate,

        "detections": frequency,

        "average_score": round(
            average_score,
            3
        ),

        "total_reliable_reads": len(
            reliable
        )
    }


    print(
        f"Vehicle {vehicle_id}"
    )

    print(
        f"FINAL PLATE: {best_plate}"
    )

    print(
        f"DETECTIONS: {frequency}"
    )

    print(
        f"AVERAGE SCORE: {average_score:.3f}"
    )

    print(
        f"RELIABLE READS: {len(reliable)}"
    )

    print("--------------------------------------------")


# ============================================
# SAVE FINAL RESULTS
# ============================================

with open(
    "final_plates.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        final_results,
        f,
        indent=4
    )


# ============================================
# COMPLETED
# ============================================

print("\n")
print("============================================")
print("PLATE CONSENSUS COMPLETED")
print("============================================")

print(
    f"Images found: {len(image_files)}"
)

print(
    f"Images processed: {processed}"
)

print(
    f"OCR results: {len(all_results)}"
)

print(
    f"Vehicles detected: {len(vehicle_results)}"
)

print(
    "Raw results: ocr_results.json"
)

print(
    "Final results: final_plates.json"
)