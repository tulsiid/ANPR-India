import os
import cv2
import time
from dotenv import load_dotenv
from inference import get_model

load_dotenv()

api_key = os.getenv("ROBOFLOW_API_KEY")

model = get_model(
    model_id="indian-anpr-sh7yg/4",
    api_key=api_key
)

frame = cv2.imread("test_video_frame.jpg")

if frame is None:
    raise FileNotFoundError("test_video_frame.jpg not found")

print("Frame:", frame.shape)

# Warm-up
print("Warming up...")

for _ in range(3):
    model.infer(frame, confidence=0.5)

print("Starting benchmark...")

start = time.time()

iterations = 10

for i in range(iterations):

    t1 = time.time()

    results = model.infer(
        frame,
        confidence=0.5
    )

    elapsed = time.time() - t1

    print(
        f"Inference {i + 1}: "
        f"{elapsed:.3f} sec "
        f"({1 / elapsed:.2f} FPS)"
    )

total = time.time() - start

print()
print("==============================")
print(f"Average: {total / iterations:.3f} sec")
print(f"Approx FPS: {iterations / total:.2f}")
print("==============================")