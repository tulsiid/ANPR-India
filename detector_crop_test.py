import os
import cv2
import time
import traceback

from dotenv import load_dotenv
from inference import get_model
import supervision as sv


# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_PATH = "test_video.mp4"

MODEL_ID = "indian-anpr-sh7yg/4"

DETECTION_CONFIDENCE = 0.30
DETECTION_IOU = 0.45

# Keep the same detector input size as the current pipeline.
INFERENCE_WIDTH = 1280

# Save a crop every N frames for each detection pass.
# Change to 1 if you want every detected crop.
SAVE_EVERY_N_FRAMES = 5

CROP_DIR = "detector_crops"
OUTPUT_PATH = "detector_crop_test.mp4"

# Safety limit so one run does not create thousands of files.
MAX_CROPS = 300


# ============================================================
# SETUP
# ============================================================

load_dotenv()

ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")

if not ROBOFLOW_API_KEY:
    raise RuntimeError(
        "ROBOFLOW_API_KEY is not set. "
        "Put your Roboflow API key in the .env file."
    )

os.makedirs(CROP_DIR, exist_ok=True)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("DETECTOR -> CROP DIAGNOSTIC")
    print("=" * 70)

    print(f"\nLoading ANPR model: {MODEL_ID}")

    model = get_model(
        model_id=MODEL_ID,
        api_key=ROBOFLOW_API_KEY
    )

    print("ANPR model loaded successfully!")

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise FileNotFoundError(
            f"Could not open video: {VIDEO_PATH}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video FPS: {fps:.2f}")
    print(f"Resolution: {width}x{height}")
    print(f"Crops will be saved in: {CROP_DIR}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out = cv2.VideoWriter(
        OUTPUT_PATH,
        fourcc,
        fps,
        (width, height)
    )

    if not out.isOpened():
        raise RuntimeError("Could not create output video.")

    frame_number = 0
    saved_crops = 0

    total_detections = 0
    inference_count = 0
    inference_time = 0.0

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            # ----------------------------------------------------
            # Resize ONLY for detector inference.
            # Crops are taken from the ORIGINAL frame.
            # ----------------------------------------------------

            infer_frame = frame
            scale = 1.0

            if width > INFERENCE_WIDTH:

                scale = INFERENCE_WIDTH / float(width)

                infer_height = int(height * scale)

                infer_frame = cv2.resize(
                    frame,
                    (INFERENCE_WIDTH, infer_height),
                    interpolation=cv2.INTER_AREA
                )

            # ----------------------------------------------------
            # Detector
            # ----------------------------------------------------

            start = time.perf_counter()

            results = model.infer(
                infer_frame,
                confidence=DETECTION_CONFIDENCE,
                iou_threshold=DETECTION_IOU
            )

            elapsed = time.perf_counter() - start

            inference_time += elapsed
            inference_count += 1

            if not results:
                out.write(frame)
                continue

            detections = sv.Detections.from_inference(
                results[0]
            )

            # Convert detector coordinates back to ORIGINAL frame.
            if scale != 1.0 and len(detections) > 0:

                detections.xyxy = detections.xyxy / scale

            total_detections += len(detections)

            display = frame.copy()

            # ----------------------------------------------------
            # Detector -> ORIGINAL FRAME crop
            # ----------------------------------------------------

            for i in range(len(detections)):

                x1, y1, x2, y2 = detections.xyxy[i]

                x1 = max(0, int(x1))
                y1 = max(0, int(y1))
                x2 = min(width, int(x2))
                y2 = min(height, int(y2))

                if x2 <= x1 or y2 <= y1:
                    continue

                crop = frame[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                crop_h, crop_w = crop.shape[:2]

                confidence = 0.0

                if detections.confidence is not None:
                    confidence = float(detections.confidence[i])

                # Draw detector box.
                cv2.rectangle(
                    display,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                label = (
                    f"DET {confidence:.2f} "
                    f"{crop_w}x{crop_h}"
                )

                cv2.putText(
                    display,
                    label,
                    (x1, max(25, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )

                # ------------------------------------------------
                # Save crops periodically.
                # ------------------------------------------------

                if (
                    frame_number % SAVE_EVERY_N_FRAMES == 0
                    and saved_crops < MAX_CROPS
                ):

                    filename = (
                        f"frame_{frame_number:06d}"
                        f"_det_{i:02d}"
                        f"_conf_{confidence:.2f}"
                        f"_{crop_w}x{crop_h}.jpg"
                    )

                    path = os.path.join(
                        CROP_DIR,
                        filename
                    )

                    cv2.imwrite(path, crop)

                    saved_crops += 1

            # ----------------------------------------------------
            # Status
            # ----------------------------------------------------

            cv2.putText(
                display,
                (
                    f"Frame: {frame_number} | "
                    f"Detections: {len(detections)} | "
                    f"Crops: {saved_crops}"
                ),
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

            out.write(display)

            cv2.imshow(
                "DETECTOR -> CROP TEST",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("\nStopping...")
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user.")

    except Exception as e:
        print(f"\nError: {e}")
        traceback.print_exc()

    finally:
        cap.release()
        out.release()
        cv2.destroyAllWindows()

    average_ms = (
        inference_time / inference_count * 1000
        if inference_count
        else 0
    )

    average_fps = (
        inference_count / inference_time
        if inference_time > 0
        else 0
    )

    print("\n" + "=" * 70)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 70)
    print(f"Frames processed: {frame_number}")
    print(f"Detector calls: {inference_count}")
    print(f"Total detections: {total_detections}")
    print(f"Crops saved: {saved_crops}")
    print(f"Average detector time: {average_ms:.1f} ms")
    print(f"Detector FPS: {average_fps:.2f}")
    print(f"\nCrop folder: {CROP_DIR}")
    print(f"Output video: {OUTPUT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
