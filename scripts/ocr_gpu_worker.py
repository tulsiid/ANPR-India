import sys
import types
import json
import re
import os
import time

# Unused inference integrations are disabled before imports.
os.environ.setdefault("CORE_MODEL_GAZE_ENABLED", "False")
os.environ.setdefault("CORE_MODEL_SAM_ENABLED", "False")
os.environ.setdefault("CORE_MODEL_SAM3_ENABLED", "False")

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

import cv2
import numpy as np
from multiprocessing.connection import Client
from paddleocr import PaddleOCR


# ============================================================
# CONFIGURATION
# ============================================================

MIN_PLATE_WIDTH = 30
MIN_PLATE_HEIGHT = 10
OCR_CONFIDENCE = 0.35

# Every OCR variant is normalised to a fixed HEIGHT instead of a fixed
# upscale factor.  A near plate (huge crop) no longer becomes a 2000+ px
# image, a far plate (tiny crop) still gets a strong upscale, and the
# recogniser always sees the plate at a consistent scale.
TARGET_H_SINGLE_ROW = 128
TARGET_H_TWO_ROW = 224
TWO_ROW_MAX_ASPECT = 3.0      # crop width/height below this => two-row plate
MAX_UPSCALE = 8.0

# Early exit.  A variant set is abandoned as soon as the result is already
# decided, so redundant GPU passes are skipped.
EARLY_EXIT_SCORE = 0.90        # one very confident, strictly valid registration
EARLY_EXIT_AGREE_SCORE = 0.60  # two different variants agree on the same plate
EARLY_EXIT_MIN_LEN = 6

INDIAN_STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CH", "CG", "DD", "DL", "DN",
    "GA", "GJ", "HR", "HP", "JK", "JH", "KA", "KL", "LA", "LD",
    "MP", "MH", "MN", "ML", "MZ", "NL", "OD", "OR", "PB", "PY",
    "RJ", "SK", "TN", "TS", "TR", "UK", "UP", "WB",
}


# ============================================================
# TEXT CLEANING
# ============================================================

def normalize_raw_text(text):
    if text is None:
        return ""

    text = str(text).upper().strip()
    return re.sub(r"[^A-Z0-9]", "", text)


def clean_plate(text):
    """
    Remove plate branding only when it is clearly a leading
    branding token. Never remove an IND occurring inside a
    legitimate registration string.
    """
    text = normalize_raw_text(text)

    if text.startswith("INDIA"):
        text = text[5:]
    elif text.startswith("IND"):
        text = text[3:]

    # The Indian branding can also be read as a suffix, e.g.
    # KL22P6735INO. Remove it only when the registration immediately before
    # the token ends in a digit, so a genuine registration is not shortened.
    for suffix in ("IND", "INO"):
        if text.endswith(suffix) and len(text) >= 7 and text[-4].isdigit():
            text = text[:-3]
            break

    return text


def plausible_plate(text):
    text = clean_plate(text)

    if len(text) < 4 or len(text) > 12:
        return False

    has_letter = any(c.isalpha() for c in text)
    has_digit = any(c.isdigit() for c in text)

    return has_letter and has_digit


# Keep these in sync with main.py.
STRICT_SERIES_NO_IO = True
_SERIES = "A-HJ-NP-Z" if STRICT_SERIES_NO_IO else "A-Z"
_STD_RE = re.compile(rf"([A-Z]{{2}})(\d{{1,2}})([{_SERIES}]{{1,3}})(\d{{4}})")
_BH_RE = re.compile(r"(\d{2})BH(\d{4})([A-HJ-NP-Z]{1,2})")


def is_valid_indian_plate(text):
    text = clean_plate(text)
    m = _STD_RE.fullmatch(text)
    if m:
        return (
            m.group(1) in INDIAN_STATE_CODES
            and int(m.group(2)) != 0
            and m.group(4) != "0000"
        )
    m = _BH_RE.fullmatch(text)
    return bool(m) and m.group(2) != "0000"


# ============================================================
# OCR RESULT EXTRACTION
# ============================================================

def _box_xyxy(box):
    try:
        if len(box) >= 4:
            return (
                float(box[0]),
                float(box[1]),
                float(box[2]),
                float(box[3]),
            )
    except Exception:
        pass

    return None


def _read_result_fields(result):
    """Return (texts, scores, boxes) from a PaddleOCR result object."""
    try:
        texts = list(result["rec_texts"])
        scores = list(result["rec_scores"])
        try:
            boxes = result["rec_boxes"]
            boxes = [] if boxes is None else list(boxes)
        except Exception:
            boxes = []
        return texts, scores, boxes
    except Exception:
        pass

    # Fallback for PaddleOCR versions that only expose .json
    try:
        data = result.json
    except Exception:
        return [], [], []

    if isinstance(data, str):
        try:
            data = json.loads(data)
        except Exception:
            return [], [], []

    if not isinstance(data, dict):
        return [], [], []

    data = data.get("res", data)

    return (
        list(data.get("rec_texts", []) or []),
        list(data.get("rec_scores", []) or []),
        list(data.get("rec_boxes", []) or []),
    )


def _order_items(items):
    """
    Reading order: group boxes into rows first, then sort left-to-right
    inside each row.  Sorting by raw (y1, x1) can put two boxes of the same
    row in the wrong order when their tops differ by a pixel or two.
    """
    if len(items) < 2:
        return list(items)

    if any(item["box"] is None for item in items):
        return list(items)

    heights = [max(1.0, item["box"][3] - item["box"][1]) for item in items]
    avg_h = sum(heights) / len(heights)

    def cy(item):
        return (item["box"][1] + item["box"][3]) * 0.5

    ordered = sorted(items, key=cy)

    rows = [[ordered[0]]]
    for item in ordered[1:]:
        row = rows[-1]
        row_cy = sum(cy(r) for r in row) / len(row)
        if abs(cy(item) - row_cy) < 0.5 * avg_h:
            row.append(item)
        else:
            rows.append([item])

    result = []
    for row in rows:
        row.sort(key=lambda item: item["box"][0])
        result.extend(row)

    return result


def extract_ocr_candidates(result):
    """
    Extract OCR text boxes individually.

    This prevents:
        IND + DL5MI293
    from being blindly concatenated into:
        INDDL5MI293
    """
    texts, scores, boxes = _read_result_fields(result)

    items = []

    for i, raw_text in enumerate(texts):
        raw = normalize_raw_text(raw_text)

        if not raw:
            continue

        try:
            score = float(scores[i])
        except Exception:
            score = 0.0

        if score < OCR_CONFIDENCE:
            continue

        box = _box_xyxy(boxes[i]) if i < len(boxes) else None

        items.append({
            "raw": raw,
            "clean": clean_plate(raw),
            "score": score,
            "box": box,
        })

    if not items:
        return []

    candidates = []

    # Individual registration-looking OCR items.
    for item in items:
        text = item["clean"]

        if plausible_plate(text):
            candidates.append((text, item["score"]))

    # Join only non-branding items.
    registration_items = [
        item for item in items
        if item["clean"]
        and item["clean"] not in {"IND", "INDIA"}
    ]

    if len(registration_items) >= 2:
        registration_items = _order_items(registration_items)

        joined = "".join(item["clean"] for item in registration_items)

        if plausible_plate(joined):
            average_score = sum(
                item["score"] for item in registration_items
            ) / len(registration_items)

            candidates.append((joined, average_score))

    # Explicitly handle OCR that merged IND into the registration.
    for item in items:
        raw = item["raw"]

        if raw.startswith("INDIA"):
            stripped = raw[5:]
        elif raw.startswith("IND"):
            stripped = raw[3:]
        else:
            stripped = ""

        if plausible_plate(stripped):
            candidates.append((stripped, item["score"]))

    # Unique candidates, preserving the strongest confidence.
    best = {}

    for text, score in candidates:
        text = clean_plate(text)

        if not text:
            continue

        if text not in best or score > best[text]:
            best[text] = float(score)

    return sorted(
        best.items(),
        key=lambda item: item[1],
        reverse=True,
    )


# ============================================================
# PREPROCESSING
# ============================================================

def _resize_to_height(image, target_h):
    """Resize to a fixed height (aspect preserved)."""
    h = image.shape[0]
    if h <= 0:
        return image

    scale = min(float(target_h) / h, MAX_UPSCALE)

    if abs(scale - 1.0) < 0.05:
        return image

    return cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA,
    )


def _target_height(width, height):
    aspect = width / float(max(1, height))
    return TARGET_H_TWO_ROW if aspect < TWO_ROW_MAX_ASPECT else TARGET_H_SINGLE_ROW


def _focused_plate_crop(crop):
    """
    Find a likely white/yellow registration region INSIDE the detector crop.

    The detector box can contain bumper/grille area around the actual plate.
    Feeding the whole box to OCR lets PaddleOCR lock onto other high-contrast
    shapes, so one additional OCR crop is made around the strongest horizontal
    plate-like region.

    This affects OCR input only; detector/tracker geometry is untouched.
    """
    if crop is None or crop.size == 0:
        return None

    h, w = crop.shape[:2]
    if w < 30 or h < 10:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    # White/reflective plate pixels.
    white = cv2.inRange(hsv, (0, 0, 125), (179, 105, 255))

    # Yellow commercial/rear plate pixels.
    yellow = cv2.inRange(hsv, (12, 65, 90), (45, 255, 255))

    mask = cv2.bitwise_or(white, yellow)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(3, w // 14), max(3, h // 12)),
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    candidates = []

    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        area = cw * ch

        if cw < max(24, int(w * 0.35)):
            continue
        if ch < max(6, int(h * 0.12)):
            continue

        aspect = cw / max(ch, 1)

        # Indian plates are normally substantially wider than tall.
        if aspect < 2.0 or aspect > 9.5:
            continue

        fill = cv2.contourArea(contour) / max(area, 1)
        if fill < 0.20:
            continue

        # Prefer broad, plate-like regions. A modest lower-position bonus
        # helps when the real plate sits below a grille.
        center_y = (y + ch / 2.0) / h
        lower_bonus = 1.0 + 0.20 * min(1.0, max(0.0, center_y))

        score = (
            (cw / w) * 2.0
            + min(aspect, 7.0) * 0.12
            + fill * 0.5
        ) * lower_bonus

        candidates.append((score, x, y, cw, ch))

    if not candidates:
        return None

    candidates.sort(reverse=True)
    _, x, y, cw, ch = candidates[0]

    # A small border keeps edge characters such as D/1 from being clipped.
    pad_x = max(2, int(cw * 0.08))
    pad_y = max(2, int(ch * 0.16))

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w, x + cw + pad_x)
    y2 = min(h, y + ch + pad_y)

    focused = crop[y1:y2, x1:x2]

    if focused.size == 0:
        return None

    return focused


def _perspective_plate_crop(crop):
    """Return a rectified plate-like region when a tilted plate is visible."""
    if crop is None or crop.size == 0:
        return None
    h, w = crop.shape[:2]
    if w < 30 or h < 10:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 125), (179, 110, 255))
    yellow = cv2.inRange(hsv, (10, 55, 80), (45, 255, 255))
    mask = cv2.bitwise_or(white, yellow)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(3, w // 18), max(3, h // 18))
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    best = None
    best_score = 0.0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < max(80.0, 0.015 * w * h):
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.035 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        pts = approx.reshape(4, 2).astype('float32')
        # Order corners: TL, TR, BR, BL.
        s = pts.sum(axis=1)
        d = pts[:, 0] - pts[:, 1]
        ordered = np.zeros((4, 2), dtype='float32')
        ordered[0] = pts[np.argmin(s)]
        ordered[2] = pts[np.argmax(s)]
        ordered[1] = pts[np.argmin(d)]
        ordered[3] = pts[np.argmax(d)]
        tl, tr, br, bl = ordered
        top = np.linalg.norm(tr - tl)
        bottom = np.linalg.norm(br - bl)
        left = np.linalg.norm(bl - tl)
        right = np.linalg.norm(br - tr)
        out_w = int(max(top, bottom))
        out_h = int(max(left, right))
        if out_w < 40 or out_h < 10:
            continue
        aspect = out_w / max(1, out_h)
        if aspect < 1.7 or aspect > 10.0:
            continue
        score = (area / (w * h)) * min(aspect / 3.0, 1.5)
        if score > best_score:
            best_score = score
            best = (ordered, out_w, out_h)

    if best is None:
        return None

    pts, out_w, out_h = best
    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype='float32',
    )
    warped = cv2.warpPerspective(
        crop,
        cv2.getPerspectiveTransform(pts, dst),
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
    )
    return warped if warped.size else None


def iter_ocr_variants(crop):
    """
    Lazily yield (name, image) OCR variants, in the same order as before:
        original, clahe, focused_colour, focused_gray, rectified_gray

    This is a generator on purpose: when OCR exits early, the expensive
    variants (focused-region search, perspective search) are never computed.
    """
    if crop is None or crop.size == 0:
        return

    h, w = crop.shape[:2]

    if w < MIN_PLATE_WIDTH or h < MIN_PLATE_HEIGHT:
        return

    pad_x = max(3, int(w * 0.08))
    pad_y = max(3, int(h * 0.15))

    padded = cv2.copyMakeBorder(
        crop, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE,
    )

    target_h = _target_height(w, h)

    colour = _resize_to_height(padded, target_h)
    yield "original", colour

    gray = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    yield "clahe", cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)

    # Plate-focused OCR crop: isolates the actual plate surface before
    # PaddleOCR sees it.
    focused = _focused_plate_crop(crop)

    if focused is not None:
        fh, fw = focused.shape[:2]

        if fw >= 24 and fh >= 6:
            focused = cv2.copyMakeBorder(
                focused,
                max(2, int(fh * 0.16)),
                max(2, int(fh * 0.16)),
                max(3, int(fw * 0.08)),
                max(3, int(fw * 0.08)),
                cv2.BORDER_REPLICATE,
            )

            focused_target_h = _target_height(fw, fh)
            focused_colour = _resize_to_height(focused, focused_target_h)

            yield "focused_colour", focused_colour

            focused_gray = cv2.cvtColor(focused_colour, cv2.COLOR_BGR2GRAY)
            yield "focused_gray", cv2.cvtColor(focused_gray, cv2.COLOR_GRAY2BGR)

    rectified = _perspective_plate_crop(crop)

    if rectified is not None:
        rh, rw = rectified.shape[:2]

        if rw >= 30 and rh >= 10:
            rectified = cv2.copyMakeBorder(
                rectified,
                max(2, int(rh * 0.14)),
                max(2, int(rh * 0.14)),
                max(3, int(rw * 0.08)),
                max(3, int(rw * 0.08)),
                cv2.BORDER_REPLICATE,
            )
            rectified = _resize_to_height(rectified, _target_height(rw, rh))
            rectified_gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
            yield "rectified_gray", cv2.cvtColor(
                rectified_gray, cv2.COLOR_GRAY2BGR
            )


# ============================================================
# SMALL VARIANT CONSENSUS
# ============================================================

def edit_distance(a, b):
    if a == b:
        return 0

    prev = list(range(len(b) + 1))

    for i, ca in enumerate(a, 1):
        curr = [i]

        for j, cb in enumerate(b, 1):
            curr.append(
                min(
                    curr[-1] + 1,
                    prev[j] + 1,
                    prev[j - 1] + (ca != cb),
                )
            )

        prev = curr

    return prev[-1]


def choose_variant_consensus(candidates):
    """
    Choose among the actual OCR outputs from this crop.

    Exact repeated output wins strongly. A near-identical output
    can support it, but this stage does not invent aggressive corrections;
    the main process handles temporal correction.

    A strictly valid Indian registration gets a clear bonus, so it is
    preferred over a malformed read of similar confidence.
    """
    if not candidates:
        return "", 0.0

    grouped = {}

    for text, score in candidates:
        text = clean_plate(text)

        if not plausible_plate(text):
            continue

        grouped.setdefault(text, []).append(float(score))

    if not grouped:
        return "", 0.0

    scored = []

    for text, scores in grouped.items():
        exact_count = len(scores)
        avg = sum(scores) / len(scores)
        max_score = max(scores)

        support = exact_count * 2.15 + avg + max_score * 0.40

        # Small bonus for longer complete plate strings.
        support += min(len(text), 10) * 0.05

        if is_valid_indian_plate(text):
            support += 2.5

        scored.append((support, exact_count, max_score, avg, text))

    scored.sort(reverse=True)

    _, _, max_score, avg, text = scored[0]

    # Return a confidence close to OCR confidence, but modestly
    # reward agreement between preprocessing variants.
    agreement = sum(
        1
        for _, _, _, _, candidate in scored
        if edit_distance(candidate, text) <= 1
    )

    final_score = min(0.99, max_score + max(0, agreement - 1) * 0.015)

    return text, max(avg, final_score * 0.92)


# ============================================================
# OCR JOB
# ============================================================

def read_plate(ocr, crop):
    """Run the variant ladder on one crop. Returns (text, score, variants_run, winner_variant)."""
    candidates = []
    agree = {}
    variants_run = 0
    winner_variant = ""

    for name, variant in iter_ocr_variants(crop):
        variants_run += 1

        try:
            results = ocr.predict(variant)
        except Exception as e:
            print(f"OCR variant error | variant={name} | {e}", flush=True)
            continue

        variant_candidates = []
        for result in results:
            variant_candidates.extend(extract_ocr_candidates(result))

        candidates.extend(variant_candidates)

        for text in {t for t, _ in variant_candidates}:
            agree[text] = agree.get(text, 0) + 1

        quick_text, quick_score = choose_variant_consensus(candidates)

        if not quick_text:
            continue

        # Only a strictly valid registration may stop the ladder on its own;
        # a confident but malformed read gets the remaining variants.
        complete = is_valid_indian_plate(quick_text)

        # A single very confident, valid read.
        if quick_score >= EARLY_EXIT_SCORE and complete:
            winner_variant = name
            break

        # Two independent preprocessing variants agree on a complete,
        # state-prefixed registration. The remaining passes would not
        # change the consensus.
        if (
            complete
            and agree.get(quick_text, 0) >= 2
            and quick_score >= EARLY_EXIT_AGREE_SCORE
        ):
            winner_variant = name
            break

    text, score = choose_variant_consensus(candidates)
    return text, score, variants_run, winner_variant


def warm_up(ocr):
    """Run one dummy plate through the model so the first real job is fast."""
    try:
        img = np.full((96, 320, 3), 255, dtype=np.uint8)
        cv2.putText(
            img, "DL8CAF5030", (8, 66),
            cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 4, cv2.LINE_AA,
        )
        ocr.predict(img)
        ocr.predict(img)
    except Exception as e:
        print(f"OCR warm-up skipped: {e}", flush=True)


# ============================================================
# MAIN
# ============================================================

def main():
    print("Starting isolated OCR worker V7...", flush=True)

    ocr = PaddleOCR(
        lang="en",
        device="gpu:0",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    warm_up(ocr)

    print("OCR GPU INITIALIZED SUCCESSFULLY", flush=True)

    host = sys.argv[1]
    port = int(sys.argv[2])
    authkey = sys.argv[3].encode()

    print(f"Connecting to ANPR process at {host}:{port}...", flush=True)

    conn = Client((host, port), authkey=authkey)

    print("Connected to ANPR process.", flush=True)

    while True:
        try:
            item = conn.recv()
        except EOFError:
            break

        if item is None:
            break

        # Protocol: (request_id, tracker_id, crop)
        # The request id is echoed back so the main process can attach the
        # result to the exact crop/frame that produced it.
        request_id, tracker_id, crop = item

        try:
            t0 = time.perf_counter()
            best_text, best_score, variants_run, winner = read_plate(ocr, crop)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # Always answer every request.
            conn.send((request_id, tracker_id, best_text, best_score))

            if best_text:
                print(
                    f"OCR | ID {tracker_id} | Read: {best_text} "
                    f"({best_score:.3f}) | variants={variants_run} | "
                    f"via={winner or 'all'} | {elapsed_ms:.0f} ms",
                    flush=True,
                )

        except Exception as e:
            print(f"OCR error | ID {tracker_id} | {e}", flush=True)

            try:
                conn.send((request_id, tracker_id, "", 0.0))
            except (BrokenPipeError, EOFError, OSError):
                break


if __name__ == "__main__":
    main()