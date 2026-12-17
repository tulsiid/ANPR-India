import os, time, cv2
from dotenv import load_dotenv
load_dotenv()
KEY = os.getenv("ROBOFLOW_API_KEY")
MODEL_ID = "indian-anpr-sh7yg/4"

import onnxruntime as ort, torch
print("ORT providers:", ort.get_available_providers())
print("torch CUDA   :", torch.cuda.is_available(), "| cuDNN", torch.backends.cudnn.version())

cap = cv2.VideoCapture("provid.mp4"); ok, frame = cap.read(); cap.release()
s = 768 / max(frame.shape[:2])
frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

def bench(label, fn, n=40):
    try:
        for _ in range(5): fn()
        t = time.perf_counter()
        for _ in range(n): fn()
        print(f"{label:28s} {(time.perf_counter()-t)/n*1000:7.1f} ms/frame")
    except Exception as e:
        print(f"{label:28s} FAILED: {type(e).__name__}: {str(e)[:150]}")

from inference import get_model
m = get_model(model_id=MODEL_ID, api_key=KEY)
print("get_model type:", type(m).__module__, type(m).__name__)
bench("get_model().infer", lambda: m.infer(frame, confidence=0.3, iou_threshold=0.45))

from inference_models import AutoModel
for be in ("onnx", "torch", "trt"):
    try:
        mm = AutoModel.from_pretrained(MODEL_ID, api_key=KEY, backend=be)
    except Exception as e:
        print(f"AutoModel[{be}] load FAILED: {str(e)[:150]}")
        continue
    bench(f"AutoModel backend={be}", lambda: mm(frame))