import sys
import types

# ------------------------------------------------------------
# Prevent ModelScope -> Torch -> cuDNN conflict
# ------------------------------------------------------------

modelscope_stub = types.ModuleType("modelscope")
modelscope_stub.snapshot_download = lambda *args, **kwargs: (
    (_ for _ in ()).throw(
        RuntimeError(
            "ModelScope should not be used - models are already cached locally."
        )
    )
)
sys.modules["modelscope"] = modelscope_stub

# ------------------------------------------------------------
# Imports
# ------------------------------------------------------------

import os
import cv2
import re
import json
import time
import traceback
import threading
import queue
import subprocess
from collections import defaultdict, Counter
from multiprocessing.connection import Listener

from dotenv import load_dotenv
from inference import get_model
import supervision as sv
from trackers import ByteTrackTracker


# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_PATH = "gemvid.mp4"
OUTPUT_PATH = "anpr_realtime_output.mp4"
RESULTS_PATH = "final_plates.json"

MODEL_ID = "indian-anpr-sh7yg/4"

# Detection
DETECTION_CONFIDENCE = 0.30
DETECTION_IOU = 0.45
INFERENCE_WIDTH = 1280

# Process every 2nd video frame.
# This keeps ByteTrack's input sequential while matching the
# detector's roughly 12 FPS throughput on this laptop.
DETECT_EVERY = 2

# OCR
OCR_CONFIDENCE = 0.35
OCR_INTERVAL = 12
MIN_PLATE_WIDTH = 30
MIN_PLATE_HEIGHT = 10
OCR_UPSCALE = 4
OCR_EARLY_EXIT_SCORE = 0.60

# Do not allow too many OCR requests to build up.
MAX_PENDING_OCR = 3

# A detector result is allowed to remain visible for only a
# short time while the next detector result is produced.
BOX_TIMEOUT_FRAMES = 6

# OCR history
MAX_RESULTS_PER_VEHICLE = 50


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()

ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")

if not ROBOFLOW_API_KEY:
    raise RuntimeError(
        "\nROBOFLOW_API_KEY is not set.\n"
        "Please put your Roboflow API key in the .env file.\n"
    )


# ============================================================
# GLOBAL STATE
# ============================================================

STOP_EVENT = threading.Event()

# Frames waiting for the detector. Unlike the old "latest frame"
# design, this preserves frame order so ByteTrack does not jump
# over an unpredictable number of frames.
DETECTION_QUEUE_SIZE = 4
detection_queue = queue.Queue(maxsize=DETECTION_QUEUE_SIZE)

# Most recent detector output.
latest_boxes = []
boxes_lock = threading.Lock()

# OCR results keyed by persistent tracker ID.
ocr_results = defaultdict(list)
ocr_lock = threading.Lock()

# Last frame on which OCR was submitted for each tracker.
last_ocr_frame = {}

# Number of OCR jobs currently sent but not yet answered.
ocr_pending = 0
ocr_pending_lock = threading.Lock()

ocr_worker_process = None
ocr_connection = None


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_plate(text):
    if text is None:
        return ""

    text = str(text).upper().strip()

    if text.startswith("IND"):
        text = text[3:]

    return re.sub(r"[^A-Z0-9]", "", text)


def plausible_plate(text):
    text = clean_plate(text)

    if len(text) < 4 or len(text) > 12:
        return False

    has_letter = any(c.isalpha() for c in text)
    has_digit = any(c.isdigit() for c in text)

    return has_letter and has_digit


# ============================================================
# OCR RESULT STORAGE
# ============================================================

def add_ocr_result(tracker_id, text, score):
    global ocr_pending

    with ocr_pending_lock:
        ocr_pending = max(0, ocr_pending - 1)

    text = clean_plate(text)

    if not text or not plausible_plate(text):
        return

    if score < OCR_CONFIDENCE:
        return

    with ocr_lock:
        ocr_results[tracker_id].append(
            {
                "plate": text,
                "score": float(score),
                "time": time.time(),
            }
        )

        if len(ocr_results[tracker_id]) > MAX_RESULTS_PER_VEHICLE:
            ocr_results[tracker_id] = ocr_results[tracker_id][
                -MAX_RESULTS_PER_VEHICLE:
            ]


def get_best_plate(tracker_id):
    with ocr_lock:
        results = list(ocr_results.get(tracker_id, []))

    if not results:
        return "", 0.0

    counter = Counter(item["plate"] for item in results)

    candidates = []

    for plate, count in counter.items():
        scores = [
            item["score"]
            for item in results
            if item["plate"] == plate
        ]

        average_score = sum(scores) / len(scores)

        # Repeated reads are much more important than a single read.
        weighted_score = count * 2.0 + average_score

        candidates.append(
            (
                weighted_score,
                average_score,
                count,
                plate,
            )
        )

    candidates.sort(reverse=True)

    best = candidates[0]

    return best[3], best[1]


# ============================================================
# DETECTION STATE
# ============================================================

def update_boxes(boxes):
    global latest_boxes

    with boxes_lock:
        latest_boxes = [dict(item) for item in boxes]


def get_boxes(current_frame_id):
    with boxes_lock:
        boxes = [dict(item) for item in latest_boxes]

    # Never draw an old detector box indefinitely.
    fresh_boxes = []

    for item in boxes:
        result_frame = int(item.get("frame_id", -999999))

        if current_frame_id - result_frame <= BOX_TIMEOUT_FRAMES:
            fresh_boxes.append(item)

    return fresh_boxes


# ============================================================
# DETECTOR
# ============================================================

def inference_worker(model, tracker, ocr_conn):
    global ocr_pending

    print("Detector worker: ready.", flush=True)

    while not STOP_EVENT.is_set():
        try:
            frame_id, frame = detection_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        if frame is None:
            break

        try:
            height, width = frame.shape[:2]

            # Resize only for detector inference.
            infer_frame = frame
            scale = 1.0

            if width > INFERENCE_WIDTH:
                scale = INFERENCE_WIDTH / float(width)
                infer_height = max(1, int(height * scale))

                infer_frame = cv2.resize(
                    frame,
                    (INFERENCE_WIDTH, infer_height),
                    interpolation=cv2.INTER_AREA,
                )

            results = model.infer(
                infer_frame,
                confidence=DETECTION_CONFIDENCE,
                iou_threshold=DETECTION_IOU,
            )

            if not results:
                update_boxes([])
                continue

            detections = sv.Detections.from_inference(results[0])

            if scale != 1.0 and len(detections) > 0:
                detections.xyxy = detections.xyxy / scale

            # IMPORTANT:
            # ByteTrack now receives frames in chronological order
            # at a fixed interval instead of randomly skipped frames.
            detections = tracker.update(detections)

            current_boxes = []

            if detections.tracker_id is None:
                update_boxes([])
                continue

            for i, raw_tracker_id in enumerate(detections.tracker_id):
                tracker_id = int(raw_tracker_id)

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

                if detections.confidence is not None:
                    detection_conf = float(detections.confidence[i])
                else:
                    detection_conf = 0.0

                # ------------------------------------------------
                # OCR scheduling
                # ------------------------------------------------

                if tracker_id != -1:
                    previous_ocr = last_ocr_frame.get(
                        tracker_id,
                        -999999,
                    )

                    should_ocr = (
                        frame_id - previous_ocr >= OCR_INTERVAL
                    )

                    with ocr_pending_lock:
                        can_submit = ocr_pending < MAX_PENDING_OCR

                    if should_ocr and can_submit:
                        crop_h, crop_w = crop.shape[:2]

                        if (
                            crop_w >= MIN_PLATE_WIDTH
                            and crop_h >= MIN_PLATE_HEIGHT
                        ):
                            try:
                                ocr_conn.send(
                                    (
                                        tracker_id,
                                        crop.copy(),
                                    )
                                )

                                last_ocr_frame[tracker_id] = frame_id

                                with ocr_pending_lock:
                                    ocr_pending += 1

                            except (BrokenPipeError, EOFError, OSError):
                                STOP_EVENT.set()
                                break

                # ------------------------------------------------
                # Do NOT cache the OCR text inside this box.
                #
                # draw_overlay() reads get_best_plate() at the
                # moment the frame is actually drawn. Therefore an
                # OCR result that arrived a moment ago is immediately
                # visible even if the detector has not produced its
                # next result yet.
                # ------------------------------------------------

                current_boxes.append(
                    {
                        "tracker_id": tracker_id,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "detect_conf": detection_conf,
                        "frame_id": frame_id,
                    }
                )

            update_boxes(current_boxes)

        except Exception as e:
            print(f"Detector error: {e}", flush=True)
            traceback.print_exc()


# ============================================================
# DRAWING
# ============================================================

def draw_text_background(image, text, x, y):
    (text_w, text_h), baseline = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        2,
    )

    top = max(0, y - text_h - 10)
    right = min(image.shape[1] - 1, x + text_w + 10)
    bottom = min(image.shape[0] - 1, y + baseline)

    cv2.rectangle(
        image,
        (x, top),
        (right, bottom),
        (0, 255, 0),
        -1,
    )

    cv2.putText(
        image,
        text,
        (x + 5, y - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )


def draw_overlay(frame, boxes, frame_id, display_fps):
    output = frame.copy()

    for item in boxes:
        x1 = item["x1"]
        y1 = item["y1"]
        x2 = item["x2"]
        y2 = item["y2"]

        tracker_id = item["tracker_id"]
        detect_conf = item["detect_conf"]

        # --------------------------------------------------------
        # LIVE OCR LOOKUP
        # --------------------------------------------------------
        # This is the key change for the "OCR recognized it but
        # video did not show it" problem.
        # --------------------------------------------------------

        plate, plate_score = get_best_plate(tracker_id)

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        if plate:
            label = (
                f"{plate}  "
                f"ID:{tracker_id}  "
                f"OCR:{plate_score:.2f}"
            )
        else:
            label = (
                f"ID:{tracker_id}  "
                f"DET:{detect_conf:.2f}"
            )

        label_y = max(y1, 30)

        draw_text_background(
            output,
            label,
            x1,
            label_y,
        )

    with ocr_pending_lock:
        pending = ocr_pending

    status = (
        f"Frame: {frame_id} | "
        f"Tracked: {len(boxes)} | "
        f"OCR Pending: {pending} | "
        f"Display FPS: {display_fps:.1f}"
    )

    cv2.putText(
        output,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return output


# ============================================================
# FINAL RESULTS
# ============================================================

def save_final_results():
    final_results = {}

    with ocr_lock:
        vehicle_ids = list(ocr_results.keys())

    for tracker_id in sorted(vehicle_ids):
        plate, score = get_best_plate(tracker_id)

        if not plate:
            continue

        with ocr_lock:
            reads = len(ocr_results[tracker_id])

        final_results[str(tracker_id)] = {
            "plate": plate,
            "average_score": round(score, 3),
            "reads": reads,
        }

    with open(
        RESULTS_PATH,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            final_results,
            f,
            indent=4,
        )

    return final_results


# ============================================================
# MAIN
# ============================================================

def main():
    global ocr_worker_process
    global ocr_connection

    print()
    print("=" * 70)
    print("REAL-TIME ANPR")
    print("GPU DETECTOR + BYTE TRACK + ISOLATED GPU OCR")
    print("=" * 70)
    print()

    # --------------------------------------------------------
    # Detector
    # --------------------------------------------------------

    print(f"Loading ANPR model: {MODEL_ID}")

    model = get_model(
        model_id=MODEL_ID,
        api_key=ROBOFLOW_API_KEY,
    )

    print("ANPR model loaded successfully!")

    # --------------------------------------------------------
    # Tracker
    # --------------------------------------------------------

    print("Loading tracker...")

    tracker = ByteTrackTracker()

    print("Tracker loaded successfully!")

    # --------------------------------------------------------
    # OCR subprocess
    # --------------------------------------------------------

    ocr_worker_path = os.path.join(
        os.path.dirname(__file__),
        "ocr_gpu_worker.py",
    )

    ocr_listener = Listener(
        ("127.0.0.1", 0),
        authkey=b"anpr_ocr",
    )

    ocr_host, ocr_port = ocr_listener.address

    ocr_worker_process = subprocess.Popen(
        [
            sys.executable,
            ocr_worker_path,
            ocr_host,
            str(ocr_port),
            "anpr_ocr",
        ]
    )

    print(
        f"OCR subprocess started on "
        f"{ocr_host}:{ocr_port}"
    )

    print("Waiting for OCR worker connection...")

    ocr_connection = ocr_listener.accept()

    print("OCR worker connected.")

    ocr_listener.close()

    # --------------------------------------------------------
    # Video
    # --------------------------------------------------------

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

    print()
    print(f"Video FPS: {fps:.2f}")
    print(f"Resolution: {width}x{height}")
    print()

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out = cv2.VideoWriter(
        OUTPUT_PATH,
        fourcc,
        fps,
        (width, height),
    )

    if not out.isOpened():
        raise RuntimeError(
            "Could not create output video."
        )

    # --------------------------------------------------------
    # Detector thread
    # --------------------------------------------------------

    detector_thread = threading.Thread(
        target=inference_worker,
        args=(
            model,
            tracker,
            ocr_connection,
        ),
        daemon=True,
    )

    detector_thread.start()

    # --------------------------------------------------------
    # Main video loop
    # --------------------------------------------------------

    frame_number = 0
    start_time = time.perf_counter()
    last_report_time = start_time
    displayed_since_report = 0

    try:
        while True:
            ret, frame = cap.read()

            if not ret or frame is None:
                break

            frame_number += 1

            # ------------------------------------------------
            # Feed detector every Nth frame.
            #
            # Crucially, frames enter the detector in order.
            # ------------------------------------------------

            if frame_number % DETECT_EVERY == 0:
                try:
                    detection_queue.put_nowait(
                        (
                            frame_number,
                            frame.copy(),
                        )
                    )
                except queue.Full:
                    # Detector is slightly behind. Drop this
                    # frame rather than feeding it out of order.
                    pass

            # ------------------------------------------------
            # Collect every OCR result that is ready.
            # ------------------------------------------------

            while ocr_connection.poll():
                try:
                    tracker_id, text, score = (
                        ocr_connection.recv()
                    )

                    add_ocr_result(
                        tracker_id,
                        text,
                        score,
                    )

                except (EOFError, OSError):
                    STOP_EVENT.set()
                    break

            # ------------------------------------------------
            # Get fresh detector boxes.
            # ------------------------------------------------

            boxes = get_boxes(frame_number)

            # ------------------------------------------------
            # FPS
            # ------------------------------------------------

            displayed_since_report += 1
            now = time.perf_counter()

            display_fps = (
                displayed_since_report
                / max(
                    now - last_report_time,
                    0.001,
                )
            )

            # ------------------------------------------------
            # Draw
            # ------------------------------------------------

            display = draw_overlay(
                frame,
                boxes,
                frame_number,
                display_fps,
            )

            cv2.imshow(
                "REAL-TIME ANPR",
                display,
            )

            out.write(display)

            # ------------------------------------------------
            # Console report
            # ------------------------------------------------

            if now - last_report_time >= 2.0:
                with ocr_pending_lock:
                    pending = ocr_pending

                print(
                    f"Frame {frame_number} | "
                    f"Tracked: {len(boxes)} | "
                    f"OCR Pending: {pending} | "
                    f"Display FPS: {display_fps:.1f}"
                )

                last_report_time = now
                displayed_since_report = 0

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("\nStopping...")
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user.")

    finally:
        STOP_EVENT.set()

        try:
            detection_queue.put_nowait(
                (-1, None)
            )
        except queue.Full:
            pass

        if ocr_connection is not None:
            try:
                ocr_connection.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass

        detector_thread.join(timeout=3)

        if ocr_worker_process is not None:
            try:
                if ocr_worker_process.poll() is None:
                    ocr_worker_process.terminate()
                    ocr_worker_process.wait(timeout=3)
            except Exception:
                pass

        cap.release()
        out.release()
        cv2.destroyAllWindows()

    # --------------------------------------------------------
    # Final results
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("FINAL PLATE RESULTS")
    print("=" * 70)
    print()

    final_results = save_final_results()

    if final_results:
        for tracker_id in sorted(
            final_results,
            key=lambda x: int(x),
        ):
            result = final_results[tracker_id]

            print(
                f"Vehicle {tracker_id}: "
                f"{result['plate']} | "
                f"score={result['average_score']:.3f} | "
                f"reads={result['reads']}"
            )
    else:
        print("No reliable plate text was obtained.")

    print()
    print(f"Output video: {OUTPUT_PATH}")
    print(f"Results JSON: {RESULTS_PATH}")
    print()


if __name__ == "__main__":
    main()
