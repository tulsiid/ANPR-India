import sys, time, os, cv2

path = sys.argv[1] if len(sys.argv) > 1 else "provid.mp4"

print("cv2", cv2.__version__)
for line in cv2.getBuildInformation().splitlines():
    if any(k in line for k in ("FFMPEG", "avcodec", "GUI", "Win32 UI", "CUDA:")):
        print("  ", line.strip())

def decode(label, mode, n=240):
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_HW_ACCELERATION, mode])
    if not cap.isOpened():
        print(f"{label:10s} could not open"); return
    cc = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((cc >> (8 * i)) & 255) for i in range(4))
    cap.read()
    t = time.perf_counter(); k = 0
    while k < n and cap.read()[0]:
        k += 1
    fps = k / (time.perf_counter() - t)
    print(f"{label:10s} codec={codec} hw_in_use={int(cap.get(cv2.CAP_PROP_HW_ACCELERATION))} -> {fps:5.1f} fps decode-only")
    cap.release()

decode("HW any", cv2.VIDEO_ACCELERATION_ANY)
decode("HW d3d11", cv2.VIDEO_ACCELERATION_D3D11)
decode("software", cv2.VIDEO_ACCELERATION_NONE)

# ---- detector profile ----
cap = cv2.VideoCapture(path); ok, frame = cap.read(); cap.release()
s = 768 / max(frame.shape[:2])
frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

from dotenv import load_dotenv; load_dotenv()
from inference import get_model
m = get_model(model_id="indian-anpr-sh7yg/4", api_key=os.getenv("ROBOFLOW_API_KEY"))
sess = getattr(m, "onnx_session", None)
print("ONNX providers in use:", sess.get_providers() if sess else "no onnx_session attribute")
for _ in range(5): m.infer(frame, confidence=0.3, iou_threshold=0.45)

import cProfile, pstats
pr = cProfile.Profile(); pr.enable()
for _ in range(40): m.infer(frame, confidence=0.3, iou_threshold=0.45)
pr.disable()
pstats.Stats(pr).sort_stats("tottime").print_stats(12)