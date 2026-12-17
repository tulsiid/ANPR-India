import os
import cv2
from dotenv import load_dotenv
from inference import get_model

# Load .env
load_dotenv()

api_key = os.getenv("ROBOFLOW_API_KEY")

if not api_key:
    raise ValueError("ROBOFLOW_API_KEY not found in .env")

# Roboflow Version 4 model
MODEL_ID = "indian-anpr-sh7yg/4"

# Test image
IMAGE_PATH = "20230620_161311.jpg"

print("Loading model...")

model = get_model(
    model_id=MODEL_ID,
    api_key=api_key
)

print("Model loaded successfully!")

# Read image
image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(
        f"Could not find image: {IMAGE_PATH}"
    )

print("Running inference...")

results = model.infer(
    image,
    confidence=0.5
)

result = results[0]

print("\n===== DETECTIONS =====")

for prediction in result.predictions:
    print(
        f"Class: {prediction.class_name} | "
        f"Confidence: {prediction.confidence:.2f} | "
        f"x={prediction.x:.1f}, "
        f"y={prediction.y:.1f}, "
        f"w={prediction.width:.1f}, "
        f"h={prediction.height:.1f}"
    )

print("======================")

# Draw bounding boxes
for prediction in result.predictions:

    x = int(prediction.x)
    y = int(prediction.y)
    w = int(prediction.width)
    h = int(prediction.height)

    x1 = int(x - w / 2)
    y1 = int(y - h / 2)
    x2 = int(x + w / 2)
    y2 = int(y + h / 2)

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    label = (
        f"{prediction.class_name} "
        f"{prediction.confidence:.2f}"
    )

    cv2.putText(
        image,
        label,
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

# Save result
output_path = "anpr_result.jpg"

cv2.imwrite(output_path, image)

print(f"\nResult saved to: {output_path}")