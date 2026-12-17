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
import re
import cv2
import math
import json
import time
import queue
import threading
import traceback
import subprocess
import argparse
from datetime import datetime
from collections import defaultdict
from functools import lru_cache
from multiprocessing.connection import Listener

from dotenv import load_dotenv
from inference import get_model
import supervision as sv
from trackers import ByteTrackTracker


# ============================================================
# CONFIGURATION
# ============================================================

# Filled in at start-up from the command line (see parse_arguments()):
#   python .\scripts\main.py "your_video_name.mp4"
# Every run gets its own folder:  outputs/<video>_<date>_<time>/
VIDEO_PATH = None
OUTPUT_PATH = None
RESULTS_PATH = None
SOURCE_NAME = ""

MODEL_ID = "indian-anpr-sh7yg/4"

# ---- Speed switches ------------------------------------------------
# Show the live preview window. Set False for the fastest possible batch run
# (no window, no waitKey; stop with Ctrl+C).
SHOW_PREVIEW = True

# Run the detector on every Nth frame. 0 = automatic: roughly 30 detector
# cycles per second (60 fps source -> every 2nd frame, 30 fps -> every frame).
# Frames in between still get a display/output frame with motion-projected
# boxes. Set 1 to detect on every frame.
DETECT_STRIDE = 0

# Optional detection region (fractions of the frame): (x1, y1, x2, y2).
# Cropping to the road/lane area gives far plates more detector pixels AND
# is cheaper. None = whole frame.   Example: (0.0, 0.25, 1.0, 1.0)
DETECT_ROI = None

# Ask OpenCV/FFmpeg for hardware video decoding (silently ignored if the
# OpenCV build does not support it). Set False if you see decode errors.
USE_HW_DECODE = True

# Preview AND saved output are rendered at this size (never larger than the
# source). The long/short sides are swapped automatically for portrait video.
RENDER_MAX_LONG_SIDE = 1280
RENDER_MAX_SHORT_SIDE = 720

# ---- Detection -----------------------------------------------------
DETECTION_CONFIDENCE = 0.30
DETECTION_IOU = 0.45
INFERENCE_WIDTH = 768   # longest side of the detector input

# ---- OCR scheduling -------------------------------------------------
OCR_CONFIDENCE = 0.35
MIN_PLATE_WIDTH = 10
MIN_PLATE_HEIGHT = 5

OCR_INTERVAL_READABLE = 6
OCR_RETRY_INTERVAL_UNREADABLE = 3
OCR_MAX_PER_CYCLE = 2
OCR_NEW_TRACK_PRIORITY = True
MAX_PENDING_OCR = 3

# After a plate is LOCKED, OCR is only requested again when the plate becomes
# clearly larger / more readable (a better crop can still correct the lock),
# and never more than this many times per track.
LOCKED_OCR_WIDTH_GAIN = 1.20
LOCKED_OCR_READABILITY_GAIN = 0.08
LOCKED_OCR_MAX_PER_TRACK = 24

# ---- Tracking -------------------------------------------------------
TRACK_MAX_MISSED_FRAMES = 24
TRACK_MATCH_MIN_SCORE = 0.45
TRACK_APPEARANCE_WEIGHT = 0.45
TRACK_GEOMETRY_WEIGHT = 0.55
TRACK_REUSE_GAP = 12
TRACK_APPEARANCE_THRESHOLD = 0.42
TRACK_SIZE_RATIO_LIMIT = 2.8
TRACK_RAW_ID_BONUS = 0.08
TRACK_RAW_ID_MAX_GAP = 2
TRACK_STRONG_MATCH_SCORE = 0.68
TRACK_STRONG_IOU = 0.20

# ---- Fast vehicles ---------------------------------------------------
# A fast plate jumps many pixels between detector cycles, so plain IoU /
# distance matching splits ONE vehicle into several short tracks that each
# collect a single OCR read and therefore never reach LOCKED. These settings
# keep one identity per vehicle and let fast, blurred plates lock.

# Motion-aware association. Distances are in plate-height units (tracks with a
# known velocity) or plate-WIDTH units (first jump of a brand-new track).
TRACK_MOTION_PRED_TOL = 1.5
TRACK_MOTION_REACH_WIDTHS = 1.6
TRACK_MOTION_MIN_APPEARANCE = 0.30
TRACK_MOTION_MAX_AREA_RATIO = 2.0

# Blurred fast plates have low sharpness, so the normal 0.38 gate would never
# even send them to OCR. Vehicles WITHOUT an accepted read yet use this gate.
READABILITY_UNREAD_MIN = 0.28

# Extra lock path for plates read confidently by OCR but with low image
# readability (motion blur): 2+ agreeing reads on different frames, a valid
# state-prefixed plate, high raw OCR confidence and a minimum plate width.
# NOTE: this path is disabled unless ALLOW_BLUR_LOCK = True (see below).
FAST_LOCK_MIN_SCORE = 0.60
FAST_LOCK_MIN_RAW = 0.72
FAST_LOCK_MIN_WIDTH = 36

# (Unused since the single-read exit lock was removed; kept so old tuning
# notes still make sense. Exit locking now uses the strict _lock_check().)
EXIT_LOCK_FRAMES = 20
EXIT_LOCK_MIN_RAW_SINGLE = 0.85
EXIT_LOCK_MIN_RAW_MULTI = 0.60

# If a fast vehicle's track still splits, reads of the SAME plate text that
# were taken close together in time are pooled into one track.
POOL_MAX_FRAME_GAP = 150

# Optional ByteTrack overrides. Names are checked against the installed
# version's signature (and the available parameters are printed at start-up),
# so a name that does not exist is ignored. Example if fast plates are never
# confirmed by ByteTrack:  {"minimum_consecutive_frames": 1}
TRACKER_KWARGS = {"minimum_consecutive_frames": 1}

# ---- OCR history / display locking ----------------------------------
MAX_RESULTS_PER_VEHICLE = 50

OCR_DISPLAY_MIN_SCORE = 0.48
DISPLAY_HIGH_CONFIDENCE_LOCK_SCORE = 0.90
DISPLAY_HIGH_CONFIDENCE_MIN_SCORE = 0.75
DISPLAY_SWITCH_READS = 3
DISPLAY_MATCH_SIMILARITY = 0.82

LOCK_MIN_SCORE = 0.48
LOCK_MIN_SUPPORT = 2
LOCK_MIN_DISTINCT_FRAMES = 2

READABILITY_VERIFY_MIN = 0.38
READABILITY_LOCK_MIN = 0.70
READABILITY_LOCK_STRONG = 0.78

STRICT_SERIES_NO_IO = True         # series letters I and O are not issued
STATE_RTO_MAX = {}                 # optional, e.g. {"XX": nn}; enforced only when present
LOCK_MIN_EXACT_READS = 2           # identical text on this many distinct frames
LOCK_RIVAL_MARGIN = 1              # must beat the best valid look-alike by this many reads
LOCK_MIN_AVG_RAW = 0.80
LOCK_MIN_CROP_WIDTH = 60           # px on the full-res frame, a first guess: tune from the new width= in the LOCK log
ALLOW_BLUR_LOCK = False            # the old low-readability "confident" path

DISPLAY_NEAR_UPDATE_MIN_QUALITY = 0.40
DISPLAY_NEAR_UPDATE_STRONG_QUALITY = 0.58
DISPLAY_NEAR_UPDATE_MIN_SCORE = 0.52
DISPLAY_NEAR_UPDATE_STRONG_SCORE = 0.74
DISPLAY_NEAR_UPDATE_QUALITY_GAIN = 0.04
DISPLAY_NEAR_UPDATE_MAX_RECENT_READS = 8
DISPLAY_NEAR_UPDATE_READS = 2
DISPLAY_NEAR_UPDATE_WIDTH_GAIN = 0.12
DISPLAY_NEAR_UPDATE_STRONG_WIDTH_GAIN = 0.10

# ---- UI -------------------------------------------------------------
UI_LABEL_EXTRA_WIDTH = 12
UI_LABEL_MAX_WIDTH = 260

# ---- OCR correction tables ------------------------------------------
INDIAN_STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CH", "CG", "DD", "DL", "DN",
    "GA", "GJ", "HR", "HP", "JK", "JH", "KA", "KL", "LA", "LD",
    "MP", "MH", "MN", "ML", "MZ", "NL", "OD", "OR", "PB", "PY",
    "RJ", "SK", "TN", "TS", "TR", "UK", "UP", "WB",
}

OCR_CONFUSIONS = {
    # High-frequency OCR confusions seen on reflective/blurred plates.
    "O": ("0", "D"),
    "D": ("O", "0"),
    "0": ("8", "O", "D", "Q"),
    "Q": ("0", "O"),
    "A": ("4",),
    "4": ("A",),
    "S": ("5",),
    "5": ("S",),
    "I": ("1", "L"),
    "1": ("I", "L"),
    "L": ("1", "I"),
    "B": ("8",),
    "Z": ("2",),
    "2": ("Z",),
    "G": ("6", "C"),
    "6": ("G", "C"),
    # Lower-frequency character-shape confusions. These are candidates only;
    # repeated OCR evidence and plate structure still decide the winner.
    "C": ("G", "6"),
    "M": ("N",),
    "N": ("M",),
    "V": ("Y",),
    "Y": ("V",),
    "T": ("I", "1"),
    "P": ("F",),
    "F": ("P",),
    # Digits frequently confused on blurred plates.
    # (A second "0" entry used to follow here and silently overrode the
    # ("8", "O", "D", "Q") entry above, so it has been removed.)
    "9": ("8",),
    "8": ("9", "0", "B"),
}

_BODY_RE_MIXED = re.compile(r"[0-9]{1,4}[A-Z]{0,3}[0-9]{3,4}")
_BODY_RE_NUMERIC = re.compile(r"[0-9]{4,8}")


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
# STAGE TIMER (prints average ms per stage every 2 seconds)
# ============================================================

class StageTimer:
    def __init__(self):
        self._lock = threading.Lock()
        self._total = defaultdict(float)
        self._count = defaultdict(int)

    def add(self, name, seconds):
        with self._lock:
            self._total[name] += seconds
            self._count[name] += 1

    def report(self):
        with self._lock:
            parts = [
                f"{name}={self._total[name] / max(1, self._count[name]) * 1000.0:.1f}ms"
                for name in sorted(self._total)
            ]
            self._total.clear()
            self._count.clear()
        return " ".join(parts)


TIMER = StageTimer()


# ============================================================
# GLOBAL STATE
# ============================================================

STOP_EVENT = threading.Event()

# Frames waiting for the detector (frame_id, full_frame, preview_frame).
DETECTION_QUEUE_SIZE = 2
detection_queue = queue.Queue(maxsize=DETECTION_QUEUE_SIZE)

# Most recent detector output. Boxes persist until the detector publishes its
# next state; the display loop projects them forward by motion.
latest_boxes = []
latest_boxes_frame_id = -1
previous_boxes = []
previous_boxes_frame_id = -1
boxes_lock = threading.Lock()

# OCR results keyed by stable plate-track ID.
ocr_results = defaultdict(list)
ocr_lock = threading.Lock()
ocr_result_sequence = 0

# Every OCR response stays tied to the exact crop/frame that produced it via
# a request id (echoed back by the OCR worker).
ocr_request_meta = {}
ocr_request_meta_lock = threading.Lock()
ocr_inflight_tracks = set()
_next_ocr_request_id = 0

last_ocr_frame = {}
last_ocr_quality = {}
last_ocr_readability = {}
ocr_track_stats = {}
accepted_ocr_tracks = set()
track_last_seen = {}
pooled_keys = defaultdict(set)
pooled_links = set()
_ACTIVE_STRIDE = 1

ocr_worker_process = None
ocr_connection = None

# Live display state, keyed by stable track id. Consensus/locking is computed
# when an OCR result ARRIVES and cached here; the render loop only reads it.
display_states = {}
display_state_lock = threading.Lock()
_EMPTY_VIEW = ('', 0.0, 'READING', 0, False, False)

# ============================================================
# TRACK INSTANCE MANAGEMENT
# ============================================================
#
# ByteTrack is a strong temporal signal, but OCR identity is NOT tied directly
# to its raw integer ID. We keep our own active plate tracks and match
# detections frame-to-frame with geometry + crop appearance, which prevents raw
# ID reuse from mixing OCR histories.

track_instances = {}
next_track_instance_id = 0
track_instance_lock = threading.Lock()


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ab = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = aa + ab - inter
    return inter / union if union > 0 else 0.0


def track_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def track_box_dimensions(box):
    x1, y1, x2, y2 = box
    return max(1.0, x2 - x1), max(1.0, y2 - y1)


def appearance_features(gray):
    """Per-crop appearance signature, computed ONCE per detection.

    Same maths as the old crop_appearance_similarity(), but the 64x24 patch and
    the histogram are no longer rebuilt for every (track, detection) pair.
    """
    try:
        patch = cv2.resize(gray, (64, 24), interpolation=cv2.INTER_AREA)
        patch = cv2.GaussianBlur(patch, (3, 3), 0)
        patch = patch.astype('float32') / 255.0
        patch0 = patch - patch.mean()
        norm_sq = float((patch0 * patch0).sum())

        hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
        cv2.normalize(hist, hist)
        return (patch0, norm_sq, hist)
    except Exception:
        return None


def appearance_similarity(fa, fb):
    if fa is None or fb is None:
        return 0.0
    try:
        denom = (fa[1] * fb[1]) ** 0.5
        corr = float((fa[0] * fb[0]).sum() / denom) if denom > 1e-8 else 0.0
        corr_score = max(0.0, min(1.0, (corr + 1.0) * 0.5))

        hist_score = max(
            0.0,
            min(
                1.0,
                (float(cv2.compareHist(fa[2], fb[2], cv2.HISTCMP_CORREL)) + 1.0) * 0.5,
            ),
        )
        return 0.70 * corr_score + 0.30 * hist_score
    except Exception:
        return 0.0


def _new_track_instance(raw_id, bbox, frame_id, app, detection_conf):
    global next_track_instance_id
    sid = next_track_instance_id
    next_track_instance_id += 1
    track_instances[sid] = {
        'session_id': sid,
        'raw_id': int(raw_id),
        'last_frame': int(frame_id),
        'bbox': tuple(float(v) for v in bbox),
        'app': app,
        'velocity': (0.0, 0.0),
        'width': max(1.0, float(bbox[2] - bbox[0])),
        'height': max(1.0, float(bbox[3] - bbox[1])),
        'det_conf': float(detection_conf),
        'missed': 0,
        'hits': 1,
    }
    return sid


def _track_match_score(track, bbox, app, raw_id, frame_id):
    gap = max(1, int(frame_id - track['last_frame']))
    old_box = track['bbox']
    old_c = track_center(old_box)
    new_c = track_center(bbox)
    ow, oh = track_box_dimensions(old_box)
    nw, nh = track_box_dimensions(bbox)

    iou = box_iou(old_box, bbox)
    scale = max(6.0, min(ow, oh, nw, nh))
    distance = ((new_c[0] - old_c[0]) ** 2 + (new_c[1] - old_c[1]) ** 2) ** 0.5
    shift = distance / scale

    vx, vy = track.get('velocity', (0.0, 0.0))
    vel_known = int(track.get('hits', 1)) >= 2
    pc = (old_c[0] + vx * gap, old_c[1] + vy * gap)
    pred_dist = ((new_c[0] - pc[0]) ** 2 + (new_c[1] - pc[1]) ** 2) ** 0.5 / scale

    # Compare against where the plate SHOULD be (like ByteTrack's Kalman
    # prediction), not only where it was. For slow plates this changes nothing.
    pred_iou = 0.0
    if vel_known:
        dx, dy = vx * gap, vy * gap
        pred_iou = box_iou(
            (old_box[0] + dx, old_box[1] + dy, old_box[2] + dx, old_box[3] + dy),
            bbox,
        )
    iou_eff = max(iou, pred_iou)
    shift_eff = min(shift, pred_dist) if vel_known else shift

    area_ratio = max(ow * oh, nw * nh) / max(1.0, min(ow * oh, nw * nh))
    aspect_old = ow / oh
    aspect_new = nw / nh
    aspect_delta = abs(aspect_old - aspect_new) / max(aspect_old, aspect_new, 1e-6)

    iou_score = min(1.0, iou_eff / 0.45)
    shift_score = max(0.0, 1.0 - shift_eff / 2.2)
    pred_score = max(0.0, 1.0 - pred_dist / 2.5)
    size_score = max(0.0, 1.0 - max(0.0, area_ratio - 1.0) / 2.5)
    aspect_score = max(0.0, 1.0 - aspect_delta)
    geometry = (
        0.34 * iou_score + 0.26 * shift_score + 0.18 * pred_score
        + 0.12 * size_score + 0.10 * aspect_score
    )

    appearance = (
        appearance_similarity(track.get('app'), app)
        if track.get('app') is not None else 0.0
    )

    # A recent ByteTrack ID is only a continuity bonus (an ID < 0 means
    # "unconfirmed" and carries no information).
    raw_ok = (
        int(raw_id) >= 0
        and int(raw_id) == int(track.get('raw_id', -1))
        and gap <= TRACK_RAW_ID_MAX_GAP
    )
    raw_bonus = TRACK_RAW_ID_BONUS if raw_ok else 0.0

    total = (
        TRACK_GEOMETRY_WEIGHT * geometry
        + TRACK_APPEARANCE_WEIGHT * appearance
        + raw_bonus
    )

    # Fast-motion continuity: the plate moved a long way but consistently with
    # its own motion (or, for a brand-new track, within a plausible reach).
    reach_w = distance / max(6.0, max(ow, nw))
    cycles = min(3, max(1, int(round(gap / float(max(1, _ACTIVE_STRIDE))))))
    motion_ok = False
    if area_ratio <= TRACK_MOTION_MAX_AREA_RATIO:
        if vel_known and pred_dist <= TRACK_MOTION_PRED_TOL:
            motion_ok = True
        elif not vel_known and reach_w <= TRACK_MOTION_REACH_WIDTHS * cycles:
            motion_ok = True
    if raw_ok and reach_w <= 6.0 and area_ratio <= 3.0:
        motion_ok = True
    if motion_ok and not (raw_ok or appearance >= TRACK_MOTION_MIN_APPEARANCE):
        motion_ok = False

    if motion_ok:
        total = max(
            total,
            TRACK_MATCH_MIN_SCORE + 0.02 + 0.10 * appearance
            - 0.03 * min(reach_w, 4.0),
        )

    return total, geometry, appearance, shift_eff, area_ratio, gap, motion_ok, iou_eff


def assign_plate_track(raw_id, bbox, frame_id, app, detection_conf, reserved_ids=None):
    """Assign a detection to an independent stable plate-track instance."""
    reserved_ids = reserved_ids or set()

    with track_instance_lock:
        # Which active tracks already own OCR history (computed once).
        with ocr_lock:
            history_ids = {
                sid for sid in track_instances if ocr_results.get(sid)
            }

        candidates = []
        for sid, track in track_instances.items():
            if sid in reserved_ids:
                continue
            gap = frame_id - track['last_frame']
            if gap < 0 or gap > TRACK_MAX_MISSED_FRAMES:
                continue
            (score, geometry, appearance, shift, area_ratio, gap,
             motion_ok, iou_eff) = _track_match_score(
                track, bbox, app, raw_id, frame_id
            )

            match_ok = score >= TRACK_MATCH_MIN_SCORE

            # A track that already has OCR history must not be recycled by a
            # weak appearance-only match.
            if sid in history_ids and not (
                score >= TRACK_STRONG_MATCH_SCORE
                or (
                    geometry >= 0.55
                    and iou_eff >= TRACK_STRONG_IOU
                )
                or (
                    appearance >= TRACK_APPEARANCE_THRESHOLD
                    and geometry >= 0.42
                )
                or motion_ok
            ):
                match_ok = False

            if match_ok:
                candidates.append(
                    (score, sid, geometry, appearance, shift, area_ratio, gap,
                     motion_ok, iou_eff)
                )

        candidates.sort(reverse=True)

        chosen = None
        if candidates:
            (_, sid, geometry, appearance, shift, area_ratio, gap,
             motion_ok, candidate_iou) = candidates[0]
            track = track_instances[sid]
            has_ocr_history = sid in history_ids

            # A jump that does not follow the plate's own motion is a new plate
            # even if the raw ID matches. Motion-consistent jumps (fast
            # vehicles) are NOT breaks.
            identity_break = (
                has_ocr_history
                and (
                    gap > TRACK_REUSE_GAP
                    or (
                        not motion_ok
                        and (
                            (gap >= 2 and candidate_iou < 0.05 and shift > 0.75)
                            or (gap >= 1 and candidate_iou < 0.01 and shift > 1.10)
                        )
                    )
                    or (area_ratio > 2.20 and geometry < 0.48)
                )
            )

            severe_break = identity_break or (
                gap > TRACK_REUSE_GAP
            ) or (
                not motion_ok and shift > 3.0 and candidate_iou < 0.05
            ) or (
                area_ratio > TRACK_SIZE_RATIO_LIMIT and geometry < 0.45
            )

            if not severe_break:
                chosen = sid
                old_c = track_center(track['bbox'])
                new_c = track_center(bbox)
                dt = max(1, frame_id - track['last_frame'])
                observed_vx = (new_c[0] - old_c[0]) / dt
                observed_vy = (new_c[1] - old_c[1]) / dt
                ovx, ovy = track.get('velocity', (0.0, 0.0))
                if int(track.get('hits', 1)) <= 1:
                    # First observed jump: trust it fully, so a fast plate has
                    # a usable velocity from its second detection on.
                    track['velocity'] = (observed_vx, observed_vy)
                else:
                    track['velocity'] = (
                        0.5 * ovx + 0.5 * observed_vx,
                        0.5 * ovy + 0.5 * observed_vy,
                    )
                track['last_frame'] = int(frame_id)
                track['bbox'] = tuple(float(v) for v in bbox)
                track['raw_id'] = int(raw_id)
                track['width'], track['height'] = track_box_dimensions(bbox)
                track['det_conf'] = float(detection_conf)
                track['missed'] = 0
                track['hits'] = int(track.get('hits', 1)) + 1
                if app is not None:
                    track['app'] = app

        if chosen is None:
            chosen = _new_track_instance(raw_id, bbox, frame_id, app, detection_conf)
            print(
                f'TRACK | raw={raw_id} -> new={chosen} | frame={frame_id}',
                flush=True,
            )

        # Mark old tracks that were not updated as missed. They are kept
        # briefly so an occluded plate can reconnect without losing history.
        for sid, track in track_instances.items():
            if sid != chosen and frame_id - track['last_frame'] > 0:
                track['missed'] = frame_id - track['last_frame']

        stale = [
            sid for sid, track in track_instances.items()
            if frame_id - track['last_frame'] > TRACK_MAX_MISSED_FRAMES
        ]
        for sid in stale:
            del track_instances[sid]

        return chosen


# ============================================================
# TEXT CLEANING
# ============================================================

@lru_cache(maxsize=16384)
def clean_plate(text):
    if text is None:
        return ""

    text = str(text).upper().strip()

    if text.startswith("IND"):
        text = text[3:]

    return re.sub(r"[^A-Z0-9]", "", text)


@lru_cache(maxsize=16384)
def plausible_plate(text):
    text = clean_plate(text)

    if len(text) < 4 or len(text) > 12:
        return False

    has_letter = any(c.isalpha() for c in text)
    has_digit = any(c.isdigit() for c in text)

    return has_letter and has_digit


@lru_cache(maxsize=65536)
def levenshtein_distance(a, b):
    """Exact edit distance (Myers/Hyyro bit-parallel; same result as the DP)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    # b (the shorter string) is the bit-vector pattern, a is scanned.
    m = len(b)
    peq = {}
    for i, ch in enumerate(b):
        peq[ch] = peq.get(ch, 0) | (1 << i)
    mask = (1 << m) - 1
    last = 1 << (m - 1)
    pv, mv, score = mask, 0, m
    for ch in a:
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & last:
            score += 1
        elif mh & last:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv
    return score


@lru_cache(maxsize=131072)
def plate_similarity(a, b):
    a, b = clean_plate(a), clean_plate(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a.startswith(b) or a.endswith(b) or b.startswith(a) or b.endswith(a):
        return min(len(a), len(b)) / max(len(a), len(b))
    dist = levenshtein_distance(a, b)
    return 1.0 - dist / max(len(a), len(b))


@lru_cache(maxsize=16384)
def normalize_ocr_plate(text):
    text = clean_plate(text)
    if not text:
        return ''

    # Conservative ambiguity repair only in the state-code positions.
    chars = list(text)
    if len(chars) >= 2:
        for i in range(min(2, len(chars))):
            if chars[i] == '0':
                chars[i] = 'O'
            elif chars[i] == '1':
                chars[i] = 'I'
    return ''.join(chars)


# ============================================================
# OCR RESULT STORAGE
# ============================================================

def _pop_ocr_request_meta(request_id):
    with ocr_request_meta_lock:
        return ocr_request_meta.pop(int(request_id), None)


def _pool_matching_reads_locked(track_id, item):
    """Pool reads of the SAME plate text taken close in time (ocr_lock held).

    A fast vehicle can still be split into several tracks. When another track
    holds a read with exactly the same valid plate text from nearby frames, that
    track is the same vehicle, so its (original) reads are copied into this one.
    Evidence from the same text agreeing is what the lock rules need.
    """
    global ocr_result_sequence

    plate = clean_plate(item['plate'])
    frame = int(item.get('source_frame', -1))
    if frame < 0 or not _display_plate_is_valid(plate):
        return 0

    seen = pooled_keys[track_id]
    added = 0

    for other_id, other_reads in ocr_results.items():
        if other_id == track_id or not other_reads:
            continue

        near = [
            r for r in other_reads
            if 'pooled_from' not in r
            and int(r.get('source_frame', -1)) >= 0
            and abs(int(r['source_frame']) - frame) <= POOL_MAX_FRAME_GAP
        ]
        if not near or not any(clean_plate(r['plate']) == plate for r in near):
            continue

        for r in near:
            key = (other_id, int(r['seq']))
            if key in seen:
                continue
            seen.add(key)
            ocr_result_sequence += 1
            copy = dict(r)
            copy['seq'] = int(ocr_result_sequence)
            copy['pooled_from'] = int(other_id)
            ocr_results[track_id].append(copy)
            added += 1

        pooled_links.add(frozenset((int(track_id), int(other_id))))

    if added:
        ocr_results[track_id].sort(
            key=lambda r: (int(r.get('source_frame', -1)), int(r['seq']))
        )
        print(
            f"POOL | ID {track_id} | plate={plate} | +{added} reads from split tracks",
            flush=True,
        )

    return added


def add_ocr_result(request_id, track_id, text, score):
    """Store one OCR response and refresh that track's cached display state."""
    global ocr_result_sequence

    meta = _pop_ocr_request_meta(request_id)

    with ocr_request_meta_lock:
        ocr_inflight_tracks.discard(int(track_id))

    text = normalize_ocr_plate(text)
    if not text or not plausible_plate(text) or score < OCR_CONFIDENCE:
        # The request is still consumed even if the OCR text is rejected.
        return

    with ocr_lock:
        ocr_result_sequence += 1
        item = {
            'plate': text,
            'score': float(score),
            'time': time.time(),
            'seq': int(ocr_result_sequence),
            # Quality of the exact crop that produced this OCR result.
            'crop_quality': float(meta.get('quality', 0.0)) if meta else 0.0,
            'readability': float(meta.get('readability', 0.0)) if meta else 0.0,
            'clarity': float(meta.get('clarity', 0.0)) if meta else 0.0,
            'size_score': float(meta.get('size_score', 0.0)) if meta else 0.0,
            'detection_conf': float(meta.get('detection_conf', 0.0)) if meta else 0.0,
            'crop_width': int(meta.get('crop_width', 0)) if meta else 0,
            'crop_height': int(meta.get('crop_height', 0)) if meta else 0,
            'source_frame': int(meta['frame_id']) if meta else -1,
            'source_bbox': tuple(float(v) for v in meta['bbox']) if meta else None,
        }

        ocr_results[track_id].append(item)
        _pool_matching_reads_locked(track_id, item)

        print(
            f"OCR RESULT | ID {track_id} | plate={text} | "
            f"score={float(score):.2f} | "
            f"reads={len(ocr_results[track_id])}",
            flush=True,
        )

        if len(ocr_results[track_id]) > MAX_RESULTS_PER_VEHICLE:
            ocr_results[track_id] = ocr_results[track_id][-MAX_RESULTS_PER_VEHICLE:]

    # A complete, strictly valid registration lets the track fall back to the
    # slower "readable" OCR interval.
    if is_valid_indian_plate(text):
        accepted_ocr_tracks.add(int(track_id))

    update_display_view(track_id)


def _get_ocr_reads(track_id):
    with ocr_lock:
        return list(ocr_results.get(track_id, []))


# ============================================================
# OCR CONSENSUS
# ============================================================
#
# All functions below are pure functions of the OCR history. They are called
# only when a NEW OCR result arrives (never per rendered frame), and the string
# level helpers are memoised because the same OCR strings repeat constantly.

@lru_cache(maxsize=16384)
def _indian_plate_structure_score(text):
    """
    Conservative structural score (NOT a hard validator):
      state-prefix + digits + optional letters + final digits
      and state-prefix + numeric body.
    """
    text = clean_plate(text)

    if len(text) < 6 or len(text) > 12:
        return 0.0

    score = 0.0

    if text[:2] in INDIAN_STATE_CODES:
        score += 1.40
    else:
        score -= 0.60

    body = text[2:]

    if _BODY_RE_MIXED.fullmatch(body):
        score += 1.25

    if _BODY_RE_NUMERIC.fullmatch(body):
        score += 0.85

    return score


@lru_cache(maxsize=16384)
def _narrow_ol_to_dl(text):
    """
    Targets only the observed invalid OL prefix failure. Not a global O->D
    rule: it is allowed only when the resulting registration has a plausible
    Indian-plate structure.
    """
    text = normalize_ocr_plate(text)
    if not text.startswith("OL") or len(text) < 6:
        return None

    candidate = "DL" + text[2:]

    if _indian_plate_structure_score(candidate) >= 1.4:
        return candidate

    return None


@lru_cache(maxsize=8192)
def _format_repair_candidates(text):
    """
    Character-class-aware Indian registration alternatives.

    Repairs only positions that violate a plausible plate layout (letter where a
    digit is expected and vice versa), keeping the original reading as evidence.
    Only real layouts are tried: SS + 1-2 digits + 1-3 letters + 4 digits.
    """
    text = normalize_ocr_plate(text)
    if not text or len(text) < 6 or len(text) > 12:
        return frozenset()

    candidates = {text}

    layouts = []
    for first_digits in (1, 2):
        for letters in (1, 2, 3):
            if first_digits + letters + 4 == len(text) - 2:
                layouts.append(
                    "L" * 2 + "D" * first_digits + "L" * letters + "D" * 4
                )

    prefix_options = {text[:2]}
    for code in INDIAN_STATE_CODES:
        if levenshtein_distance(text[:2], code) <= 1:
            prefix_options.add(code)

    for layout in layouts:
        beams = {
            prefix + text[2:]
            for prefix in prefix_options
            if len(prefix) == 2
        }
        for pos, expected in enumerate(layout):
            if pos < 2:
                continue

            ch = text[pos]
            replacements = set(OCR_CONFUSIONS.get(ch, ()))
            replacements = {
                repl for repl in replacements
                if (repl.isdigit() if expected == "D" else repl.isalpha())
            }

            current = set(beams)
            for base in list(beams):
                ch = base[pos]
                if expected == "D" and not ch.isdigit():
                    for repl in replacements:
                        current.add(base[:pos] + repl + base[pos + 1:])
                elif expected == "L" and not ch.isalpha():
                    for repl in replacements:
                        current.add(base[:pos] + repl + base[pos + 1:])

            scored = []
            for candidate in current:
                if not plausible_plate(candidate):
                    continue
                structural = _indian_plate_structure_score(candidate)
                edits = sum(a != b for a, b in zip(text, candidate))
                scored.append(
                    (
                        structural,
                        -edits,
                        candidate[:2] in INDIAN_STATE_CODES,
                        candidate,
                    )
                )
            scored.sort(reverse=True)
            beams = {item[3] for item in scored[:24]}

        candidates.update(beams)

    return frozenset(candidates)


@lru_cache(maxsize=8192)
def _ocr_candidate_variants(text):
    """
    Conservative OCR alternatives. OCR is NEVER globally rewritten: a small set
    of possible plates is created and repeated observations, confusion
    compatibility and Indian plate structure rank them.
    """
    text = normalize_ocr_plate(text)
    if not text:
        return frozenset()

    candidates = {text}

    ol_to_dl = _narrow_ol_to_dl(text)
    if ol_to_dl:
        candidates.add(ol_to_dl)

    # Pass 1: one visual-character correction.
    one_edit = set()
    for i, ch in enumerate(text):
        for repl in OCR_CONFUSIONS.get(ch, ()):
            candidate = text[:i] + repl + text[i + 1:]
            if plausible_plate(candidate):
                one_edit.add(candidate)
                candidates.add(candidate)

    # Pass 2: a second correction, only from a promising one-edit candidate.
    promising = set()
    for candidate in one_edit:
        structural = _indian_plate_structure_score(candidate)
        valid_state = candidate[:2] in INDIAN_STATE_CODES
        if valid_state or structural >= 1.40:
            promising.add(candidate)

    for base in promising:
        base_score = _indian_plate_structure_score(base)
        for i, ch in enumerate(base):
            for repl in OCR_CONFUSIONS.get(ch, ()):
                candidate = base[:i] + repl + base[i + 1:]
                if not plausible_plate(candidate):
                    continue

                candidate_score = _indian_plate_structure_score(candidate)
                if (
                    candidate_score >= base_score
                    or candidate_score >= 1.40
                    or candidate[:2] in INDIAN_STATE_CODES
                ):
                    candidates.add(candidate)

    # State/UT prefix repair (one-character prefix errors are common).
    if len(text) >= 2:
        prefix = text[:2]
        for code in INDIAN_STATE_CODES:
            if levenshtein_distance(prefix, code) != 1:
                continue

            base = code + text[2:]
            if plausible_plate(base):
                candidates.add(base)

            base_score = _indian_plate_structure_score(base)
            for i in range(2, len(base)):
                ch = base[i]
                for repl in OCR_CONFUSIONS.get(ch, ()):
                    candidate = base[:i] + repl + base[i + 1:]
                    if not plausible_plate(candidate):
                        continue
                    if _indian_plate_structure_score(candidate) >= base_score:
                        candidates.add(candidate)

    return frozenset(candidates)


@lru_cache(maxsize=131072)
def _ocr_evidence_similarity(candidate, observed):
    """
    Similarity used only for OCR evidence. Slightly more tolerant than
    plate_similarity so that OL8000S12 can support DL8000512 as a one/two
    character OCR confusion, while exact matches still dominate.
    """
    candidate = clean_plate(candidate)
    observed = clean_plate(observed)

    if not candidate or not observed:
        return 0.0

    if candidate == observed:
        return 1.0

    if len(candidate) != len(observed):
        return plate_similarity(candidate, observed)

    mismatches = 0
    compatible = 0

    for a, b in zip(candidate, observed):
        if a == b:
            continue
        mismatches += 1
        if b in OCR_CONFUSIONS.get(a, ()) or a in OCR_CONFUSIONS.get(b, ()):
            compatible += 1

    if mismatches == 0:
        return 1.0

    if compatible == mismatches and mismatches <= 2:
        return 0.90 - 0.08 * (mismatches - 1)

    return plate_similarity(candidate, observed)


def _clamp01(value):
    return max(0.0, min(1.0, float(value)))


def _temporal_consensus_candidate(results):
    """
    A candidate built only when multiple OCR observations of the same length
    agree character-by-character (weighted by score, crop quality, width and
    recency). Always an ADDITIONAL candidate, never a forced replacement.
    """
    if len(results) < 2:
        return None

    grouped = defaultdict(list)
    for item in results:
        text = clean_plate(item.get('plate', ''))
        if 6 <= len(text) <= 12:
            grouped[len(text)].append(item)

    if not grouped:
        return None

    length, group = max(
        grouped.items(),
        key=lambda kv: (len(kv[1]), kv[0])
    )
    if len(group) < 2:
        return None

    # Per-observation weights do not depend on the character position.
    texts = []
    weights = []
    for age_rank, item in enumerate(group):
        score = _clamp01(item.get('score', 0.0))
        quality = _clamp01(item.get('crop_quality', 0.0))
        width_score = min(int(item.get('crop_width', 0)) / 140.0, 1.0)
        recency_weight = 1.0 + 0.04 * age_rank
        evidence_weight = 0.45 * score + 0.35 * quality + 0.20 * width_score
        texts.append(clean_plate(item['plate']))
        weights.append(max(0.20, evidence_weight) * recency_weight)

    votes = []
    for pos in range(length):
        position_weights = defaultdict(float)
        total = 0.0

        for text, weight in zip(texts, weights):
            position_weights[text[pos]] += weight
            total += weight

        if not position_weights or total <= 0:
            return None

        char, char_weight = max(position_weights.items(), key=lambda kv: kv[1])

        # Require a clear majority at every position.
        if char_weight / total < 0.55:
            return None

        votes.append(char)

    candidate = ''.join(votes)

    if not plausible_plate(candidate):
        return None

    if candidate[:2] not in INDIAN_STATE_CODES:
        return None

    # Never invent a completely new plate.
    if not any(
        levenshtein_distance(candidate, text) <= 2
        for text in texts
    ):
        return None

    return candidate


def _prepare_evidence(results):
    """(observed_clean, score, evidence_score) for every OCR read, once."""
    prepared = []
    for item in results:
        observed = clean_plate(item['plate'])
        score = _clamp01(item.get('score', 0.0))
        quality = _clamp01(item.get('crop_quality', 0.0))
        width_score = min(int(item.get('crop_width', 0)) / 140.0, 1.0)
        evidence_score = max(
            0.20,
            min(1.0, 0.50 * score + 0.30 * quality + 0.20 * width_score),
        )
        prepared.append((observed, score, evidence_score))
    return prepared


def _group_prepared(prepared):
    """observed text -> [(read_index, raw_score, evidence_score), ...]"""
    groups = {}
    for idx, (observed, score, evidence_score) in enumerate(prepared):
        groups.setdefault(observed, []).append((idx, score, evidence_score))
    return groups


def _ocr_candidate_score(candidate, prepared, ctx):
    """
    Score a candidate from the complete OCR history. Repeated agreement is
    intentionally more important than a single high-confidence OCR read.

    Reads are grouped by text so the similarity work is done once per DISTINCT
    text, and reads that contribute nothing are skipped. The contributing reads
    are still summed in their original order, so the result is bit-identical to
    the plain per-read loop.
    """
    groups = ctx.get('groups')
    if groups is None:
        groups = _group_prepared(prepared)

    lc = len(candidate)
    contrib = []   # (read_index, kind, sim, suffix, raw_score, evidence_score)

    for observed, items in groups.items():
        if observed == candidate:
            for idx, score, evidence_score in items:
                contrib.append((idx, 0, 1.0, False, score, evidence_score))
            continue

        sim = _ocr_evidence_similarity(candidate, observed)
        kind = 1 if sim >= 0.88 else (2 if sim >= 0.78 else 3)

        # Partial OCR read: a shorter result matching the suffix of a longer
        # candidate is useful evidence, never a complete plate by itself.
        suffix = 4 <= len(observed) < lc and candidate.endswith(observed)

        if kind == 3 and not suffix:
            continue

        for idx, score, evidence_score in items:
            contrib.append((idx, kind, sim, suffix, score, evidence_score))

    contrib.sort()

    exact_count = 0
    compatible_count = 0
    support = 0.0
    best_raw_score = 0.0

    for _idx, kind, sim, suffix, score, evidence_score in contrib:
        if kind == 0:
            exact_count += 1
            support += 2.25 + 1.25 * evidence_score
            best_raw_score = max(best_raw_score, score)
            continue

        if kind == 1:
            compatible_count += 1
            support += 1.15 * sim + 0.80 * evidence_score
            best_raw_score = max(best_raw_score, score)
        elif kind == 2:
            compatible_count += 1
            support += 0.55 * sim + 0.45 * evidence_score

        if suffix:
            compatible_count += 1
            support += 0.95 + 0.55 * evidence_score

    structure_bonus = _indian_plate_structure_score(candidate)

    format_repair_bonus = 0.0
    format_matches = 0
    for observed, items in groups.items():
        if len(observed) != lc or observed == candidate:
            continue
        mismatches = [
            (a, b) for a, b in zip(candidate, observed) if a != b
        ]
        if mismatches and len(mismatches) <= 3:
            compatible = all(
                b in OCR_CONFUSIONS.get(a, ())
                or a in OCR_CONFUSIONS.get(b, ())
                for a, b in mismatches
            )
            if compatible:
                format_matches += len(items)

    if format_matches and structure_bonus >= 2.0:
        format_repair_bonus = min(2.40, 0.85 * format_matches)

    observed_structure_max = ctx['observed_structure_max']
    structure_repair_bonus = 0.0
    if structure_bonus > observed_structure_max and structure_bonus >= 1.40:
        structure_repair_bonus = min(
            0.90, 0.30 * (structure_bonus - observed_structure_max)
        )

    narrow_dl_bonus = 0.0
    if candidate.startswith("DL") and lc >= 6 and ctx['ol_scores']:
        narrow_dl_bonus = min(
            1.75,
            sum(0.80 + 0.25 * s for s in ctx['ol_scores'])
        )

    state_bonus = structure_bonus
    repeat_bonus = min(exact_count, 5) * 0.45
    compatible_bonus = min(compatible_count, 5) * 0.15

    # A short exact read (e.g. MI293) must not erase a longer state-prefixed
    # observation such as DLSMI293.
    longer_evidence = any(
        len(observed) > lc
        and _ocr_evidence_similarity(candidate, observed) >= 0.72
        for observed in groups
    )
    truncation_bonus = 0.35 if longer_evidence and lc >= 6 else 0.0

    temporal_bonus = 0.75 if (
        ctx['temporal'] and candidate == ctx['temporal']
    ) else 0.0

    total = (
        support
        + state_bonus
        + structure_repair_bonus
        + format_repair_bonus
        + repeat_bonus
        + compatible_bonus
        + truncation_bonus
        + narrow_dl_bonus
        + temporal_bonus
    )

    return total, exact_count, compatible_count, best_raw_score


_BEST_PLATE_CACHE = {}


def get_best_plate(results):
    """Memoised wrapper: identical read history -> identical answer.

    The same history is often scored twice in a row (live display, then the
    departed-track check), so the second call is free.
    """
    try:
        key = tuple(
            (int(r['seq']), r['plate'], r.get('score'),
             r.get('crop_quality'), r.get('crop_width'))
            for r in results
        )
    except (KeyError, TypeError, ValueError):
        return _get_best_plate_uncached(results)

    hit = _BEST_PLATE_CACHE.get(key)
    if hit is not None:
        return hit

    value = _get_best_plate_uncached(results)
    if len(_BEST_PLATE_CACHE) >= 256:
        _BEST_PLATE_CACHE.clear()
    _BEST_PLATE_CACHE[key] = value
    return value


def _get_best_plate_uncached(results):
    """Conservative OCR consensus over a track's complete read history.

    Candidate correction happens AFTER collecting observations, so a single
    high-score OL8000S12 cannot automatically defeat several DL8000512 reads.
    """
    if not results:
        return '', 0.0

    candidate_set = set()
    for item in results:
        candidate_set.update(_ocr_candidate_variants(item['plate']))
        candidate_set.update(_format_repair_candidates(item['plate']))

    temporal = _temporal_consensus_candidate(results)
    if temporal:
        candidate_set.add(temporal)

    if not candidate_set:
        return '', 0.0

    prepared = _prepare_evidence(results)
    observed_set = {observed for observed, _, _ in prepared}

    ctx = {
        'temporal': temporal,
        'observed_structure_max': max(
            (_indian_plate_structure_score(observed) for observed in observed_set),
            default=0.0,
        ),
        'ol_scores': [
            float(item['score']) for item in results
            if clean_plate(item['plate']).startswith("OL")
        ],
        'groups': _group_prepared(prepared),
    }

    ranked = []

    for candidate in candidate_set:
        if not plausible_plate(candidate):
            continue

        total, exact_count, compatible_count, best_raw_score = _ocr_candidate_score(
            candidate, prepared, ctx
        )

        ranked.append({
            'plate': candidate,
            'total': total,
            'exact': exact_count,
            'compatible': compatible_count,
            'raw': best_raw_score,
        })

    if not ranked:
        return '', 0.0

    ranked.sort(
        key=lambda x: (
            x['total'],
            x['exact'],
            x['compatible'],
            x['raw'],
            len(x['plate']),
        ),
        reverse=True,
    )

    # Prefer a strictly valid Indian registration that has real evidence behind
    # it; fall back to the plain ranking only when no valid candidate exists.
    valid_ranked = [
        r for r in ranked
        if (r['exact'] or r['compatible']) and is_valid_indian_plate(r['plate'])
    ]
    pool = valid_ranked or ranked
    winner = pool[0]

    # A correction with no direct or compatible evidence is not allowed.
    if winner['exact'] == 0 and winner['compatible'] == 0:
        return '', 0.0

    # A corrected candidate may win from one strong compatible observation
    # when it has a valid state prefix and plausible structure
    # (the OL8000S12 -> DL8000512 case).
    if winner['exact'] == 0 and winner['compatible'] < 2:
        structural = _indian_plate_structure_score(winner['plate'])
        narrow_dl_fix = (
            winner['plate'].startswith("DL")
            and bool(ctx['ol_scores'])
        )
        if (structural < 2.0 or winner['raw'] < 0.55) and not narrow_dl_fix:
            winner = max(
                (r for r in pool if r['plate'] in observed_set),
                key=lambda x: (x['total'], x['raw']),
                default=winner,
            )

    # Conservative display confidence: NOT raw PaddleOCR confidence.
    evidence = min(
        1.0,
        0.45
        + min(winner['exact'], 5) * 0.09
        + min(winner['compatible'], 5) * 0.055
        + winner['raw'] * 0.22
        + (0.08 if _indian_plate_structure_score(winner['plate']) >= 1.4 else 0.0)
    )

    return winner['plate'], evidence


def _best_near_field_plate(reads):
    """Prefer the clearest/latest close-up OCR evidence for the live lock.

    The normal scorer rewards repetition, which can keep a wrong far-away
    character (C/6, V/Y) locked after the plate becomes large and clear. This
    ranks recent reads by crop size, crop quality, OCR confidence and recency.
    """
    if not reads:
        return '', 0.0, 0.0, 0, 0

    recent = reads[-DISPLAY_NEAR_UPDATE_MAX_RECENT_READS:]
    strong_reads = [
        item for item in recent
        if float(item.get('crop_quality', 0.0)) >= DISPLAY_NEAR_UPDATE_MIN_QUALITY
        and float(item.get('score', 0.0)) >= DISPLAY_NEAR_UPDATE_MIN_SCORE
        and int(item.get('crop_width', 0)) >= MIN_PLATE_WIDTH
    ]
    if not strong_reads:
        return '', 0.0, 0.0, 0, 0

    candidate_set = set()
    for item in strong_reads:
        candidate_set.update(_ocr_candidate_variants(item['plate']))
        candidate_set.update(_format_repair_candidates(item['plate']))

    ranked = []
    max_width_seen = max(int(item.get('crop_width', 0)) for item in strong_reads)

    for candidate in candidate_set:
        if not is_valid_indian_plate(candidate):
            continue

        near_total = 0.0
        exact_count = 0
        compatible_count = 0
        best_raw_score = 0.0
        max_quality = 0.0
        max_width = 0

        for idx, item in enumerate(strong_reads):
            observed = clean_plate(item['plate'])
            score = _clamp01(item.get('score', 0.0))
            quality = _clamp01(item.get('crop_quality', 0.0))
            width = int(item.get('crop_width', 0))
            width_ratio = width / max(1.0, float(max_width_seen))
            recency = 1.0 + 0.10 * idx

            sim = _ocr_evidence_similarity(candidate, observed)
            if observed == candidate:
                exact_count += 1
                near_total += (2.0 + 2.0 * score + 2.5 * quality + 1.5 * width_ratio) * recency
                best_raw_score = max(best_raw_score, score)
                max_quality = max(max_quality, quality)
                max_width = max(max_width, width)
            elif sim >= 0.88:
                compatible_count += 1
                near_total += (0.9 * sim + 1.1 * score + 2.0 * quality + 1.25 * width_ratio) * recency
                best_raw_score = max(best_raw_score, score)
                max_quality = max(max_quality, quality)
                max_width = max(max_width, width)
            elif sim >= 0.78:
                compatible_count += 1
                near_total += (0.35 * sim + 0.45 * score + 0.9 * quality + 0.7 * width_ratio) * recency

        if exact_count or compatible_count:
            ranked.append((
                near_total,
                exact_count,
                compatible_count,
                best_raw_score,
                max_quality,
                max_width,
                candidate,
            ))

    if not ranked:
        return '', 0.0, 0.0, 0, 0

    ranked.sort(reverse=True)
    winner = ranked[0]
    return winner[6], winner[3], winner[4], winner[1] + winner[2], winner[5]


# ---- Strict Indian registration validation ---------------------------------

_SERIES = "A-HJ-NP-Z" if STRICT_SERIES_NO_IO else "A-Z"
_STD_RE = re.compile(rf"([A-Z]{{2}})(\d{{1,2}})([{_SERIES}]{{1,3}})(\d{{4}})")
_BH_RE = re.compile(r"(\d{2})BH(\d{4})([A-HJ-NP-Z]{1,2})")


@lru_cache(maxsize=65536)
def is_valid_indian_plate(text):
    """Strict Indian registration: standard (SS DD LLL DDDD) or BH series."""
    text = clean_plate(text)

    m = _STD_RE.fullmatch(text)
    if m:
        state, rto, _series, number = m.groups()
        if state not in INDIAN_STATE_CODES or int(rto) == 0:
            return False
        limit = STATE_RTO_MAX.get(state)
        if limit and int(rto) > limit:
            return False
        return number != "0000"

    m = _BH_RE.fullmatch(text)
    return bool(m) and m.group(2) != "0000"


def _read_frame(read):
    f = int(read.get('source_frame', -1))
    return f if f >= 0 else 10 ** 9 + 4 * int(read.get('seq', 0))


def _distinct_frame_count(frames, min_gap=2):
    count, last = 0, None
    for f in sorted(frames):
        if last is None or f - last >= min_gap:
            count += 1
            last = f
    return count


def _lock_check(reads, plate):
    """Strict gate for locking `plate`. Returns (ok, reason)."""
    plate = clean_plate(plate)
    if not plate:
        return False, 'no candidate'
    if not is_valid_indian_plate(plate):
        return False, 'invalid Indian format'

    exact = [r for r in reads if clean_plate(r['plate']) == plate]
    exact_n = _distinct_frame_count(_read_frame(r) for r in exact)
    if exact_n < LOCK_MIN_EXACT_READS:
        return False, f'only {exact_n} identical read(s)'

    rivals = defaultdict(list)
    for r in reads:
        obs = clean_plate(r['plate'])
        if (
            obs != plate
            and is_valid_indian_plate(obs)
            and _ocr_evidence_similarity(plate, obs) >= DISPLAY_MATCH_SIMILARITY
        ):
            rivals[obs].append(_read_frame(r))
    rival_n = max((_distinct_frame_count(f) for f in rivals.values()), default=0)
    if exact_n - rival_n < LOCK_RIVAL_MARGIN:
        return False, f'ambiguous (rival has {rival_n} read(s))'

    avg_raw = sum(float(r.get('score', 0.0)) for r in exact) / len(exact)
    if avg_raw < LOCK_MIN_AVG_RAW:
        return False, f'low OCR confidence {avg_raw:.2f}'

    best_read = max(float(r.get('readability', r.get('crop_quality', 0.0))) for r in exact)
    if best_read < READABILITY_LOCK_MIN:
        return False, f'plate not clear enough ({best_read:.2f})'

    if max(int(r.get('crop_width', 0)) for r in exact) < LOCK_MIN_CROP_WIDTH:
        return False, 'plate too small'

    return True, 'ok'


def _display_plate_is_valid(plate):
    """True only for a strictly valid Indian registration."""
    return is_valid_indian_plate(plate)


def _new_display_state():
    return {
        'locked_plate': '',
        'locked_score': 0.0,
        'pending_plate': '',
        'pending_hits': 0,
        'processed_seq': 0,
        'view': _EMPTY_VIEW,
    }


def _compute_display(track_id):
    """Hysteresis-stabilised OCR result (plate, score, state, reads).

      * First guesses stay VERIFYING until repeated, readable evidence exists.
      * Once locked, one bad OCR read cannot replace the plate.
      * A different plate needs DISPLAY_SWITCH_READS new supporting reads.
      * A clearly better close-up read may correct an older distant lock.
      * EVERY lock path is gated by _lock_check() (strict Indian format,
        identical reads on distinct frames, no ambiguous rival, confidence,
        readability and size).
    """
    reads = _get_ocr_reads(track_id)
    if not reads:
        return '', 0.0, 'READING', 0

    best_plate, best_score = get_best_plate(reads)
    if not best_plate:
        return '', 0.0, 'VERIFYING', len(reads)

    # The near-field ranking is only used once a plate is LOCKED, so it is not
    # computed for tracks that are still being verified.
    near = _best_near_field_plate(reads) if _is_track_locked(track_id) else None

    with display_state_lock:
        state = display_states.setdefault(track_id, _new_display_state())

        last_seq = int(state.get('processed_seq', 0))
        new_reads = [
            item for item in reads
            if int(item.get('seq', 0)) > last_seq
        ]
        if new_reads:
            state['processed_seq'] = max(
                int(item.get('seq', 0)) for item in new_reads
            )

        if not state['locked_plate']:
            matching_evidence = [
                item for item in reads
                if _ocr_evidence_similarity(item['plate'], best_plate) >= DISPLAY_MATCH_SIMILARITY
            ]
            support = len(matching_evidence)
            valid_plate = _lock_check(reads, best_plate)[0]
            best_raw_score = max(
                (float(item.get('score', 0.0)) for item in matching_evidence),
                default=float(best_score),
            )

            readability_values = [
                float(item.get('readability', item.get('crop_quality', 0.0)))
                for item in matching_evidence
            ]
            readable_evidence = [
                item for item in matching_evidence
                if float(item.get('readability', item.get('crop_quality', 0.0))) >= READABILITY_LOCK_MIN
            ]
            source_frames = sorted({
                int(item.get('source_frame', -1))
                for item in matching_evidence
                if int(item.get('source_frame', -1)) >= 0
            })
            distinct_frame_count = 0
            last_frame_seen = None
            for source_frame in source_frames:
                if last_frame_seen is None or source_frame - last_frame_seen >= 2:
                    distinct_frame_count += 1
                    last_frame_seen = source_frame

            max_readability = max(readability_values, default=0.0)
            avg_readability = (
                sum(readability_values) / len(readability_values)
                if readability_values else 0.0
            )

            normal_lock = (
                support >= LOCK_MIN_SUPPORT
                and len(readable_evidence) >= LOCK_MIN_SUPPORT
                and distinct_frame_count >= LOCK_MIN_DISTINCT_FRAMES
                and max_readability >= READABILITY_LOCK_MIN
                and avg_readability >= READABILITY_VERIFY_MIN
                and best_score >= LOCK_MIN_SCORE
                and valid_plate
            )
            clear_lock = (
                len(readable_evidence) >= 1
                and distinct_frame_count >= LOCK_MIN_DISTINCT_FRAMES
                and max_readability >= READABILITY_LOCK_STRONG
                and best_raw_score >= DISPLAY_HIGH_CONFIDENCE_LOCK_SCORE
                and best_score >= DISPLAY_HIGH_CONFIDENCE_MIN_SCORE
                and valid_plate
            )

            raw_scores = [float(item.get('score', 0.0)) for item in matching_evidence]
            avg_raw = sum(raw_scores) / len(raw_scores) if raw_scores else 0.0
            exact_support = sum(
                1 for item in matching_evidence
                if clean_plate(item['plate']) == clean_plate(best_plate)
            )
            max_width = max(
                (int(item.get('crop_width', 0)) for item in matching_evidence),
                default=0,
            )
            confident_lock = ALLOW_BLUR_LOCK and (
                support >= 2
                and (exact_support >= 2 or support >= 3)
                and distinct_frame_count >= LOCK_MIN_DISTINCT_FRAMES
                and valid_plate
                and _indian_plate_structure_score(best_plate) >= 2.0
                and best_score >= FAST_LOCK_MIN_SCORE
                and avg_raw >= FAST_LOCK_MIN_RAW
                and max_width >= FAST_LOCK_MIN_WIDTH
            )

            if normal_lock or clear_lock or confident_lock:
                lock_path = (
                    'normal' if normal_lock
                    else 'clear' if clear_lock
                    else 'confident'
                )
                state['locked_plate'] = best_plate
                state['locked_score'] = best_score
                state['pending_plate'] = ''
                state['pending_hits'] = 0
                print(
                    f"LOCK | ID {track_id} | plate={best_plate} | score={best_score:.2f} | via={lock_path} | "
                    f"support={support} | raw={best_raw_score:.2f} | readability={max_readability:.2f}"
                    f" | width={max_width}px",
                    flush=True,
                )
                return best_plate, best_score, 'LOCKED', len(reads)

            return best_plate, best_score, 'VERIFYING', len(reads)

        locked = state['locked_plate']

        if near is None:
            near = _best_near_field_plate(reads)
        near_plate, near_raw_score, near_quality, near_read_count, near_width = near

        # A clear near-field read is stronger evidence than repeated distant
        # reads. If the new crop is substantially better, update immediately
        # for a very strong read, or after two good near-field reads.
        if near_plate and clean_plate(near_plate) != clean_plate(locked):
            # Quality/width of the reads that support the CURRENT lock. Use only
            # reads with the identical text (falling back to look-alikes), so the
            # better close-up reads of the new plate are not counted as
            # "locked" evidence and the gain stays meaningful.
            locked_reads = [
                item for item in reads
                if clean_plate(item['plate']) == clean_plate(locked)
            ] or [
                item for item in reads
                if _ocr_evidence_similarity(item['plate'], locked) >= DISPLAY_MATCH_SIMILARITY
            ]
            locked_quality = max(
                (float(item.get('crop_quality', 0.0)) for item in locked_reads), default=0.0
            )
            locked_width = max(
                (int(item.get('crop_width', 0)) for item in locked_reads), default=0
            )
            quality_gain = near_quality - locked_quality
            width_gain = (
                (near_width - locked_width) / float(max(1, locked_width))
                if locked_width > 0 else 1.0
            )

            strong_single = (
                near_read_count >= 1
                and near_quality >= DISPLAY_NEAR_UPDATE_STRONG_QUALITY
                and near_raw_score >= DISPLAY_NEAR_UPDATE_STRONG_SCORE
                and width_gain >= DISPLAY_NEAR_UPDATE_STRONG_WIDTH_GAIN
            )
            repeated_near = near_read_count >= DISPLAY_NEAR_UPDATE_READS
            clear_close_read = (
                near_quality >= DISPLAY_NEAR_UPDATE_MIN_QUALITY
                and near_raw_score >= DISPLAY_NEAR_UPDATE_MIN_SCORE
                and (quality_gain >= DISPLAY_NEAR_UPDATE_QUALITY_GAIN
                     or width_gain >= DISPLAY_NEAR_UPDATE_WIDTH_GAIN)
            )

            near_similarity = _ocr_evidence_similarity(locked, near_plate)

            similar_close_correction = (
                near_similarity >= DISPLAY_MATCH_SIMILARITY
                and clear_close_read
                and (
                    repeated_near
                    or (
                        near_quality >= DISPLAY_NEAR_UPDATE_STRONG_QUALITY
                        and near_raw_score >= DISPLAY_NEAR_UPDATE_STRONG_SCORE
                    )
                )
            )

            different_close_correction = (
                near_similarity < DISPLAY_MATCH_SIMILARITY
                and (
                    strong_single
                    or (clear_close_read and repeated_near)
                )
            )

            if (
                similar_close_correction
                or different_close_correction
            ) and _lock_check(reads, near_plate)[0]:
                state['locked_plate'] = near_plate
                state['locked_score'] = max(best_score, near_raw_score)
                state['pending_plate'] = ''
                state['pending_hits'] = 0
                print(
                    f'OCR NEAR UPDATE | ID {track_id} | old={locked} | new={near_plate} | '
                    f'similarity={near_similarity:.3f} | quality={near_quality:.3f} | gain={quality_gain:.3f} | '
                    f'width={near_width}px | width_gain={width_gain:.3f}',
                    flush=True,
                )
                return state['locked_plate'], state['locked_score'], 'LOCKED', len(reads)

        # Effectively the same plate: keep the locked text unless the new
        # representative is a stronger character-class repair.
        if _ocr_evidence_similarity(locked, best_plate) >= DISPLAY_MATCH_SIMILARITY:
            locked_structure = _indian_plate_structure_score(locked)
            best_structure = _indian_plate_structure_score(best_plate)
            repair_upgrade = (
                clean_plate(locked) != clean_plate(best_plate)
                and best_structure > locked_structure
                and best_structure >= 2.0
                and best_score >= OCR_DISPLAY_MIN_SCORE
            )

            # Never let a "repair" or a longer string overwrite the lock with
            # something that is not a strictly valid registration.
            if _display_plate_is_valid(best_plate) and (
                repair_upgrade
                or (len(best_plate) > len(locked) and best_score >= OCR_DISPLAY_MIN_SCORE)
            ):
                state['locked_plate'] = best_plate

            state['locked_score'] = best_score
            state['pending_plate'] = ''
            state['pending_hits'] = 0
            return state['locked_plate'], state['locked_score'], 'LOCKED', len(reads)

        # Different plate: require multiple NEW observations before switching.
        for item in new_reads:
            candidate = item['plate']
            if _ocr_evidence_similarity(candidate, best_plate) >= DISPLAY_MATCH_SIMILARITY:
                if _ocr_evidence_similarity(candidate, state['pending_plate']) >= DISPLAY_MATCH_SIMILARITY:
                    state['pending_hits'] += 1
                else:
                    state['pending_plate'] = candidate
                    state['pending_hits'] = 1

        if state['pending_hits'] >= DISPLAY_SWITCH_READS and _lock_check(reads, best_plate)[0]:
            state['locked_plate'] = best_plate
            state['locked_score'] = best_score
            state['pending_plate'] = ''
            state['pending_hits'] = 0
            print(
                f'OCR SWITCH | ID {track_id} | new plate={best_plate} | reads={len(reads)}',
                flush=True,
            )
            return best_plate, best_score, 'LOCKED', len(reads)

        return locked, state['locked_score'], 'LOCKED', len(reads)


def update_display_view(track_id):
    """Recompute and cache one track's display state (called per OCR result)."""
    t0 = time.perf_counter()

    plate, score, state_name, count = _compute_display(track_id)

    valid = bool(plate and _display_plate_is_valid(plate))
    stable = bool(state_name == 'LOCKED' and valid)

    with display_state_lock:
        state = display_states.setdefault(track_id, _new_display_state())
        state['view'] = (plate, score, state_name, count, valid, stable)

    TIMER.add('consensus', time.perf_counter() - t0)


def get_display_view(track_id):
    with display_state_lock:
        state = display_states.get(track_id)
        return state['view'] if state else _EMPTY_VIEW


def _is_track_locked(track_id):
    with display_state_lock:
        state = display_states.get(track_id)
        return bool(state and state.get('locked_plate'))


def finalize_departed_tracks(frame_number, force=False):
    """Lock vehicles that left the scene while still VERIFYING.

    A vehicle is locked on exit only if it passes the same strict _lock_check()
    as an in-view lock. Anything else stays unlocked and is logged UNVERIFIED
    with the reason. (The old single-read exit lock has been removed.)
    """
    with display_state_lock:
        pending_ids = [
            tid for tid, st in display_states.items()
            if not st.get('locked_plate')
        ]

    for tid in pending_ids:
        last_seen = track_last_seen.get(tid)
        if not force and (
            last_seen is None or frame_number - last_seen <= EXIT_LOCK_FRAMES
        ):
            continue

        reads = _get_ocr_reads(tid)
        if not reads:
            continue

        with display_state_lock:
            st = display_states.get(tid)
            if st is None or st.get('locked_plate'):
                continue
            if not force and st.get('exit_checked') == len(reads):
                continue
            st['exit_checked'] = len(reads)

        plate, score = get_best_plate(reads)
        ok, reason = _lock_check(reads, plate)
        if not ok:
            if plate:
                print(f"UNVERIFIED | ID {tid} | best={plate} | {reason}", flush=True)
            continue

        matching = [
            r for r in reads
            if _ocr_evidence_similarity(r['plate'], plate) >= DISPLAY_MATCH_SIMILARITY
        ]
        best_raw = max((float(r.get('score', 0.0)) for r in matching), default=0.0)

        with display_state_lock:
            st = display_states[tid]
            if st.get('locked_plate'):
                continue
            st['locked_plate'] = plate
            st['locked_score'] = score
            st['pending_plate'] = ''
            st['pending_hits'] = 0
            st['view'] = (plate, score, 'LOCKED', len(reads), True, True)

        _locked_log[tid] = (plate, len(reads))
        print(
            f"LOCK (EXIT) | ID {tid} | plate={plate} | score={score:.2f} | "
            f"support={len(matching)} | raw={best_raw:.2f}",
            flush=True,
        )


# ============================================================
# CROP QUALITY / READABILITY
# ============================================================

def expand_plate_crop(frame, bbox):
    """
    Give OCR a little context around the detector box without moving the
    detector/tracker box itself. Helps when the first/last character is clipped
    by a tight detector crop.
    """
    if frame is None or frame.size == 0:
        return None, None

    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]

    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    pad_x = max(3, int(bw * 0.12))
    pad_y = max(2, int(bh * 0.16))

    ox1 = max(0, x1 - pad_x)
    oy1 = max(0, y1 - pad_y)
    ox2 = min(width, x2 + pad_x)
    oy2 = min(height, y2 + pad_y)

    crop = frame[oy1:oy2, ox1:ox2]

    if crop.size == 0:
        return None, None

    return crop, (ox1, oy1, ox2, oy2)


def analyze_crop(crop, detection_conf):
    """One grayscale conversion feeds quality, readability AND appearance.

    Returns (quality, readability, clarity, size_score, appearance_features).
    Quality/readability values are identical to the old separate functions.
    """
    h, w = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    app = appearance_features(gray)

    if w < MIN_PLATE_WIDTH or h < MIN_PLATE_HEIGHT:
        return 0.0, 0.0, 0.0, 0.0, app

    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # crop_quality
    sharp_score = min(sharpness / 180.0, 1.0)
    width_score_q = min(w / 140.0, 1.0)
    height_score_q = min(h / 60.0, 1.0)
    det_score = max(0.0, min(float(detection_conf), 1.0))
    quality = (
        0.45 * sharp_score + 0.25 * width_score_q
        + 0.10 * height_score_q + 0.20 * det_score
    )

    # plate_readability
    clarity = min(sharpness / 220.0, 1.0)
    width_score = min(w / 180.0, 1.0)
    height_score = min(h / 40.0, 1.0)
    size_score = 0.65 * width_score + 0.35 * height_score
    quality_c = max(0.0, min(float(quality), 1.0))
    readability = max(0.0, min(1.0, 0.40 * quality_c + 0.35 * clarity + 0.25 * size_score))

    return quality, readability, clarity, size_score, app


def _ocr_candidate_due(track_id, frame_id, quality, readability, crop_width):
    """Schedule OCR from readability, never from physical distance."""
    track_id = int(track_id)
    previous = last_ocr_frame.get(track_id, -999999)
    has_read = track_id in accepted_ocr_tracks

    # LOCKED plates: only re-read when a clearly better crop exists.
    if _is_track_locked(track_id):
        stats = ocr_track_stats.get(track_id)
        if stats is None:
            return True
        if stats['count'] >= LOCKED_OCR_MAX_PER_TRACK:
            return False
        return (
            crop_width >= stats['best_w'] * LOCKED_OCR_WIDTH_GAIN
            or readability >= stats['best_read'] + LOCKED_OCR_READABILITY_GAIN
        )

    previous_quality = last_ocr_quality.get(track_id, 0.0)
    previous_readability = last_ocr_readability.get(track_id, 0.0)

    if OCR_NEW_TRACK_PRIORITY and not has_read and previous < -1000:
        return True

        # Tracks that keep failing to give a valid reading must not hog the queue.
    stats = ocr_track_stats.get(track_id)
    attempts = stats['count'] if stats else 0
    if not has_read and attempts >= 4:
        backoff = min(36, OCR_RETRY_INTERVAL_UNREADABLE * 2 ** (attempts - 3))
        return (
            frame_id - previous >= backoff
            or readability >= previous_readability + 0.08   # clearly better crop
        )

    # Until a plate is LOCKED it keeps collecting evidence at the fast retry
    # interval (a fast vehicle may only be visible for a few detector cycles).
    interval_due = frame_id - previous >= OCR_RETRY_INTERVAL_UNREADABLE

    readability_improved = readability >= previous_readability + 0.025
    quality_improved = quality >= previous_quality + 0.025
    clear_crop_retry = readability >= 0.55 and readability_improved
    return interval_due or quality_improved or clear_crop_retry


# ============================================================
# DETECTION STATE
# ============================================================

def update_boxes(boxes, frame_id):
    global latest_boxes
    global latest_boxes_frame_id
    global previous_boxes
    global previous_boxes_frame_id

    with boxes_lock:
        previous_boxes = latest_boxes
        previous_boxes_frame_id = latest_boxes_frame_id
        latest_boxes = [dict(item) for item in boxes]
        latest_boxes_frame_id = int(frame_id)


def get_boxes(current_frame_id=None):
    """Return latest boxes, projected forward to the displayed frame."""
    with boxes_lock:
        boxes = [dict(item) for item in latest_boxes]
        latest_id = int(latest_boxes_frame_id)
        prev = [dict(item) for item in previous_boxes]
        prev_id = int(previous_boxes_frame_id)

    if current_frame_id is None or latest_id < 0 or not boxes:
        return boxes

    lag = int(current_frame_id) - latest_id
    if lag <= 0 or prev_id < 0 or latest_id <= prev_id:
        return boxes

    prediction_frames = min(lag, 8)
    detector_step = max(1, latest_id - prev_id)

    prev_by_raw = {
        int(b.get("raw_tracker_id", -999999)): b
        for b in prev
        if int(b.get("raw_tracker_id", -999999)) >= 0
    }
    prev_by_stable = {
        int(b.get("tracker_id", -1)): b
        for b in prev
    }

    for box in boxes:
        raw_id = int(box.get("raw_tracker_id", -999999))
        old = prev_by_raw.get(raw_id) if raw_id >= 0 else None
        if old is None:
            old = prev_by_stable.get(int(box.get("tracker_id", -1)))
        if old is None:
            continue

        cx = (float(box["x1"]) + float(box["x2"])) * 0.5
        cy = (float(box["y1"]) + float(box["y2"])) * 0.5
        old_cx = (float(old["x1"]) + float(old["x2"])) * 0.5
        old_cy = (float(old["y1"]) + float(old["y2"])) * 0.5
        vx = (cx - old_cx) / detector_step
        vy = (cy - old_cy) / detector_step

        w = max(1.0, float(box["x2"]) - float(box["x1"]))
        h = max(1.0, float(box["y2"]) - float(box["y1"]))
        vx = max(-0.45 * w, min(0.45 * w, vx))
        vy = max(-0.45 * h, min(0.45 * h, vy))

        dx = vx * prediction_frames
        dy = vy * prediction_frames
        box["x1"] = int(round(box["x1"] + dx))
        box["x2"] = int(round(box["x2"] + dx))
        box["y1"] = int(round(box["y1"] + dy))
        box["y2"] = int(round(box["y2"] + dy))
        box["frame_id"] = int(current_frame_id)
        box["predicted"] = True

    return boxes


def get_detector_frame_id():
    with boxes_lock:
        return latest_boxes_frame_id


# ============================================================
# DETECTOR
# ============================================================

def make_infer_input(frame, small):
    """Build the detector input.

    Returns (infer_frame, scale_x, scale_y, offset_x, offset_y) such that a box
    in infer coordinates maps to source coordinates by x*scale_x+offset_x.

    The preview-size frame produced by the main loop is reused as the source of
    the downscale (1280->768 instead of 3840->768), so the 4K frame is only
    resized once. OCR crops are always taken from the full-resolution frame.
    """
    height, width = frame.shape[:2]
    offset_x = offset_y = 0
    source = frame

    if DETECT_ROI:
        fx1, fy1, fx2, fy2 = DETECT_ROI
        offset_x = max(0, int(width * fx1))
        offset_y = max(0, int(height * fy1))
        x2 = min(width, int(width * fx2))
        y2 = min(height, int(height * fy2))
        if x2 - offset_x >= 32 and y2 - offset_y >= 32:
            source = frame[offset_y:y2, offset_x:x2]
            small = None
        else:
            offset_x = offset_y = 0

    src_h, src_w = source.shape[:2]
    longest = max(src_w, src_h)

    if longest > INFERENCE_WIDTH:
        scale = INFERENCE_WIDTH / float(longest)
        infer_w = max(1, int(round(src_w * scale)))
        infer_h = max(1, int(round(src_h * scale)))

        base = source
        if (
            small is not None
            and small.shape[1] >= infer_w
            and small.shape[0] >= infer_h
        ):
            base = small

        infer_frame = cv2.resize(
            base, (infer_w, infer_h), interpolation=cv2.INTER_AREA
        )
    else:
        infer_frame = source

    scale_x = src_w / float(infer_frame.shape[1])
    scale_y = src_h / float(infer_frame.shape[0])

    return infer_frame, scale_x, scale_y, offset_x, offset_y


def process_detection_frame(model, tracker, ocr_conn, frame_id, frame, small):
    global _next_ocr_request_id

    height, width = frame.shape[:2]

    t0 = time.perf_counter()
    infer_frame, scale_x, scale_y, offset_x, offset_y = make_infer_input(frame, small)
    t1 = time.perf_counter()
    TIMER.add('det_prep', t1 - t0)

    results = model.infer(
        infer_frame,
        confidence=DETECTION_CONFIDENCE,
        iou_threshold=DETECTION_IOU,
    )
    t2 = time.perf_counter()
    TIMER.add('det_infer', t2 - t1)

    if not results:
        update_boxes([], frame_id)
        return

    detections = sv.Detections.from_inference(results[0])

    if len(detections) > 0:
        xyxy = detections.xyxy.copy()
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]] * scale_x + offset_x
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]] * scale_y + offset_y
        detections.xyxy = xyxy

    # ByteTrack receives frames in chronological order at a fixed interval.
    detections = tracker.update(detections)
    t3 = time.perf_counter()
    TIMER.add('det_track', t3 - t2)

    if detections.tracker_id is None:
        update_boxes([], frame_id)
        return

    current_boxes = []
    assigned_track_ids = set()
    ocr_candidates = []

    for i, raw_tracker_id in enumerate(detections.tracker_id):
        raw_tracker_id = int(raw_tracker_id)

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

        quality, readability, clarity, size_score, app = analyze_crop(
            crop, detection_conf
        )

        track_id = assign_plate_track(
            raw_tracker_id,
            (x1, y1, x2, y2),
            frame_id,
            app,
            detection_conf,
            reserved_ids=assigned_track_ids,
        )
        assigned_track_ids.add(track_id)
        track_last_seen[track_id] = frame_id

        crop_h, crop_w = crop.shape[:2]
        if (
            crop_w >= MIN_PLATE_WIDTH and crop_h >= MIN_PLATE_HEIGHT
            and readability >= (
                READABILITY_VERIFY_MIN if int(track_id) in accepted_ocr_tracks
                else READABILITY_UNREAD_MIN
            )
            and _ocr_candidate_due(track_id, frame_id, quality, readability, crop_w)
        ):
            with ocr_request_meta_lock:
                already_inflight = track_id in ocr_inflight_tracks

            if not already_inflight:
                ocr_candidates.append({
                    'track_id': int(track_id),
                    'bbox': (x1, y1, x2, y2),
                    'quality': float(quality),
                    'readability': float(readability),
                    'clarity': float(clarity),
                    'size_score': float(size_score),
                    'detection_conf': float(detection_conf),
                    'crop_width': int(crop_w),
                    'crop_height': int(crop_h),
                    'has_read': int(track_id) in accepted_ocr_tracks,
                })

        current_boxes.append(
            {
                "tracker_id": track_id,
                "raw_tracker_id": raw_tracker_id,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "detect_conf": detection_conf,
                "frame_id": frame_id,
                "frame_shape": (height, width),
                "hits": int(track_instances.get(track_id, {}).get("hits", 1)),
            }
        )

    # --------------------------------------------------------
    # OCR scheduling: starvation-resistant. Unread vehicles first
    # (oldest request first), then readable vehicles; the global
    # budget is readability-aware and distance-independent.
    # --------------------------------------------------------
    if ocr_candidates:
        with ocr_request_meta_lock:
            available = max(0, MAX_PENDING_OCR - len(ocr_request_meta))

        if available > 0:
            def _ocr_urgency(c):
                tid = int(c['track_id'])
                previous = int(last_ocr_frame.get(tid, -999999))
                age = max(0, int(frame_id - previous))
                unread_bonus = 100000 if not c['has_read'] else 0
                age_bonus = min(age, 240) * 100
                quality_bonus = int(float(c['quality']) * 20)
                readability_bonus = int(float(c.get('readability', 0.0)) * 80)
                return unread_bonus + age_bonus + readability_bonus + quality_bonus

            unread = [c for c in ocr_candidates if not c['has_read']]
            read = [c for c in ocr_candidates if c['has_read']]

            unread.sort(
                key=lambda c: (_ocr_urgency(c), -int(c['track_id'])),
                reverse=True,
            )
            read.sort(
                key=lambda c: (
                    _ocr_urgency(c),
                    float(c.get('readability', 0.0)),
                    int(c['track_id']),
                ),
                reverse=True,
            )

            ordered = unread + read
            budget = min(available, OCR_MAX_PER_CYCLE)
            submitted = 0

            for c in ordered:
                if submitted >= budget:
                    break

                tid = int(c['track_id'])

                try:
                    ocr_crop, ocr_crop_bbox = expand_plate_crop(frame, c['bbox'])
                    if ocr_crop is None or ocr_crop.size == 0:
                        continue

                    _next_ocr_request_id += 1
                    request_id = _next_ocr_request_id

                    with ocr_request_meta_lock:
                        ocr_request_meta[request_id] = {
                            'track_id': tid,
                            'frame_id': int(frame_id),
                            'bbox': c['bbox'],
                            'ocr_bbox': ocr_crop_bbox,
                            'quality': c['quality'],
                            'detection_conf': c['detection_conf'],
                            'crop_width': c['crop_width'],
                            'crop_height': c['crop_height'],
                            'readability': c.get('readability', 0.0),
                            'clarity': c.get('clarity', 0.0),
                            'size_score': c.get('size_score', 0.0),
                        }
                        ocr_inflight_tracks.add(tid)

                    try:
                        ocr_conn.send((request_id, tid, ocr_crop))
                    except (BrokenPipeError, EOFError, OSError):
                        with ocr_request_meta_lock:
                            ocr_request_meta.pop(request_id, None)
                            ocr_inflight_tracks.discard(tid)
                        STOP_EVENT.set()
                        break

                    last_ocr_frame[tid] = frame_id
                    last_ocr_quality[tid] = c['quality']
                    last_ocr_readability[tid] = c['readability']

                    stats = ocr_track_stats.setdefault(
                        tid, {'count': 0, 'best_w': 0, 'best_read': 0.0}
                    )
                    stats['count'] += 1
                    stats['best_w'] = max(stats['best_w'], c['crop_width'])
                    stats['best_read'] = max(stats['best_read'], c['readability'])

                    submitted += 1

                    print(
                        f"OCR SUBMIT | ID {tid} | "
                        f"readability={c.get('readability', 0.0):.2f} | "
                        f"q={c['quality']:.2f} | "
                        f"unread={not c['has_read']}",
                        flush=True,
                    )

                except Exception as e:
                    print(f"OCR submit error | ID {tid} | {e}", flush=True)

    update_boxes(current_boxes, frame_id)
    TIMER.add('det_post', time.perf_counter() - t3)


def inference_worker(model, tracker, ocr_conn):
    print("Detector worker: ready.", flush=True)

    while not STOP_EVENT.is_set():
        try:
            frame_id, frame, small = detection_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        try:
            if frame is None:
                break

            process_detection_frame(
                model, tracker, ocr_conn, frame_id, frame, small
            )

        except Exception as e:
            print(f"Detector error: {e}", flush=True)
            traceback.print_exc()

        finally:
            detection_queue.task_done()


# ============================================================
# DISPLAY SMOOTHING
# ============================================================
#
# The detector re-estimates the plate box every cycle, so it wobbles by a few
# pixels even when the plate is perfectly still. Detection, tracking and the
# OCR crops keep using the RAW boxes; only the box that is DRAWN is filtered.
# A One-Euro filter is used: very smooth while the plate is nearly still, and
# it opens up automatically when the plate moves fast, so there is no lag.

class OneEuroFilter:
    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x = None
        self.dx = 0.0

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, value, dt):
        value = float(value)
        if self.x is None:
            self.x = value
            self.dx = 0.0
            return value

        dt = max(float(dt), 1e-3)
        raw_dx = (value - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * raw_dx + (1.0 - a_d) * self.dx

        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * value + (1.0 - a) * self.x
        return self.x


class BoxSmoother:
    """Per-track smoothing of the drawn box (centre and size separately)."""

    POS_MIN_CUTOFF = 0.7
    POS_BETA = 0.02
    SIZE_MIN_CUTOFF = 0.8
    SIZE_BETA = 0.01
    DERIV_CUTOFF = 1.0
    MAX_GAP_FRAMES = 12

    def __init__(self):
        self._tracks = {}

    def _new_filters(self):
        return [
            OneEuroFilter(self.POS_MIN_CUTOFF, self.POS_BETA, self.DERIV_CUTOFF),
            OneEuroFilter(self.POS_MIN_CUTOFF, self.POS_BETA, self.DERIV_CUTOFF),
            OneEuroFilter(self.SIZE_MIN_CUTOFF, self.SIZE_BETA, self.DERIV_CUTOFF),
            OneEuroFilter(self.SIZE_MIN_CUTOFF, self.SIZE_BETA, self.DERIV_CUTOFF),
        ]

    def smooth(self, track_id, frame_number, fps, box, unit=1.0):
        """box = (x1, y1, x2, y2) in render pixels -> smoothed box."""
        fps = max(1.0, float(fps))
        unit = max(float(unit), 1e-3)
        x1, y1, x2, y2 = box

        values = (
            (x1 + x2) * 0.5 / unit,
            (y1 + y2) * 0.5 / unit,
            max(1.0, x2 - x1) / unit,
            max(1.0, y2 - y1) / unit,
        )

        entry = self._tracks.get(track_id)
        if (
            entry is None
            or frame_number < entry['frame']
            or frame_number - entry['frame'] > self.MAX_GAP_FRAMES
        ):
            entry = {'filters': self._new_filters(), 'frame': frame_number}
            self._tracks[track_id] = entry
            dt = 1.0 / fps
        else:
            dt = max(1, frame_number - entry['frame']) / fps

        entry['frame'] = frame_number

        cx, cy, w, h = [
            flt(value, dt) for flt, value in zip(entry['filters'], values)
        ]
        cx, cy, w, h = cx * unit, cy * unit, w * unit, h * unit

        return (cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5)

    def prune(self, frame_number, max_age=120):
        stale = [
            tid for tid, entry in self._tracks.items()
            if frame_number - entry['frame'] > max_age
        ]
        for tid in stale:
            del self._tracks[tid]


_box_smoother = BoxSmoother()

# Plates that have been LOCKED during this run, in the order they first locked
# (used by the side panel). Only touched by the main (render) thread.
_locked_log = {}


# ============================================================
# DRAWING / INTERFACE
# ============================================================

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX

COLOR_LOCKED = (95, 220, 110)    # BGR
COLOR_VERIFY = (0, 195, 255)
COLOR_TEXT = (242, 242, 242)
COLOR_MUTED = (165, 170, 175)
COLOR_DIM = (112, 117, 122)
COLOR_DARK = (14, 16, 18)
COLOR_RULE = (72, 76, 80)
COLOR_TRACK = (44, 47, 51)

STATUS_BAR_H = 48
PANEL_MAX_ROWS = 6

# Boxes are drawn with 1/16-pixel precision so slow motion stays smooth
# instead of stepping one whole pixel at a time.
_SUBPIXEL_SHIFT = 4
_SUBPIXEL_ONE = 1 << _SUBPIXEL_SHIFT


def _pt(x, y):
    return (int(round(x * _SUBPIXEL_ONE)), int(round(y * _SUBPIXEL_ONE)))


def _text_size(text, font, scale, thickness=1):
    (w, h), baseline = cv2.getTextSize(text, font, scale, thickness)
    return w, h, baseline


def _put_text(image, text, x, y, font, scale, color, thickness=1):
    cv2.putText(
        image, text, (int(round(x)), int(round(y))),
        font, scale, color, thickness, cv2.LINE_AA
    )


def _fit_text(text, font, scale, max_width):
    """Shorten text with '...' so it fits max_width pixels."""
    if max_width <= 0:
        return ''
    if _text_size(text, font, scale)[0] <= max_width:
        return text
    while len(text) > 1 and _text_size(text + '...', font, scale)[0] > max_width:
        text = text[:-1]
    return text + '...' if len(text) > 1 else ''


def _format_clock(seconds):
    seconds = max(0, int(seconds))
    return f'{seconds // 60:02d}:{seconds % 60:02d}'


def _blend_rect(image, x1, y1, x2, y2, color, alpha):
    """Alpha-blend a filled rectangle touching only that region."""
    h, w = image.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        return
    roi = image[y1:y2, x1:x2]
    overlay = roi.copy()
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)


def draw_corner_box(image, x1, y1, x2, y2, stable=True):
    """Thin plate outline with corner brackets (sub-pixel precision)."""
    color = COLOR_LOCKED if stable else COLOR_VERIFY
    faint = tuple(int(c * 0.55) for c in color)

    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    corner = max(8.0, min(26.0, min(bw, bh) * 0.32))

    cv2.rectangle(
        image, _pt(x1, y1), _pt(x2, y2), faint, 1, cv2.LINE_AA, _SUBPIXEL_SHIFT
    )

    segments = [
        ((x1, y1), (x1 + corner, y1)),
        ((x1, y1), (x1, y1 + corner)),
        ((x2, y1), (x2 - corner, y1)),
        ((x2, y1), (x2, y1 + corner)),
        ((x1, y2), (x1 + corner, y2)),
        ((x1, y2), (x1, y2 - corner)),
        ((x2, y2), (x2 - corner, y2)),
        ((x2, y2), (x2, y2 - corner)),
    ]
    for (ax, ay), (bx, by) in segments:
        cv2.line(
            image, _pt(ax, ay), _pt(bx, by), color, 2, cv2.LINE_AA,
            _SUBPIXEL_SHIFT
        )


def draw_label(image, plate, state_text, box_x, box_top, box_bottom,
               min_top=2, width_limit=None, accent=COLOR_LOCKED):
    """Plate text + state chip, above the box (below it if there is no room)."""
    img_h, img_w = image.shape[:2]
    stripe, pad_x, pad_y, gap, chip_pad = 3, 8, 5, 8, 5
    chip_scale = 0.36
    plate_scale = 0.56

    chip_w, chip_h, _ = _text_size(state_text, _FONT, chip_scale, 1)

    while True:
        plate_w, plate_h, _ = _text_size(plate, _FONT_BOLD, plate_scale, 1)
        total_w = stripe + pad_x + plate_w + gap + chip_w + chip_pad * 2 + 4
        if not width_limit or total_w <= width_limit or plate_scale <= 0.34:
            break
        plate_scale -= 0.02

    height = plate_h + pad_y * 2 + 2

    left = int(round(box_x))
    left = max(4, min(left, img_w - total_w - 4))
    right = left + total_w

    bottom = int(round(box_top)) - 5
    top = bottom - height
    if top < min_top:
        top = int(round(box_bottom)) + 5
        bottom = top + height
        if bottom > img_h - 4:
            bottom = img_h - 4
            top = bottom - height

    if right <= left or bottom <= top:
        return

    _blend_rect(image, left, top, right, bottom, COLOR_DARK, 0.88)
    cv2.rectangle(image, (left, top), (left + stripe - 1, bottom - 1), accent, -1)

    _put_text(
        image, plate, left + stripe + pad_x, top + pad_y + plate_h + 1,
        _FONT_BOLD, plate_scale, COLOR_TEXT, 1
    )

    chip_box_h = chip_h + 8
    chip_right = right - 3
    chip_left = chip_right - (chip_w + chip_pad * 2)
    chip_top = top + (height - chip_box_h) // 2
    cv2.rectangle(
        image, (chip_left, chip_top), (chip_right, chip_top + chip_box_h),
        accent, -1
    )
    _put_text(
        image, state_text, chip_left + chip_pad, chip_top + chip_box_h - 4,
        _FONT, chip_scale, COLOR_DARK, 1
    )


def draw_status_bar(image, display_fps, in_view_count, locked_count,
                    verifying_count, elapsed_s=0.0, progress=None,
                    source_name=''):
    """Top header: title, live counters, source name, clock, FPS, progress."""
    h, w = image.shape[:2]
    s = max(0.62, min(1.0, w / 1280.0))
    margin = 14
    base_y = int(STATUS_BAR_H * 0.5 + 7)
    small = 0.46 * s + 0.02

    _blend_rect(image, 0, 0, w, STATUS_BAR_H, COLOR_DARK, 0.86)

    # ---- title ----
    title_scale = 0.70 * s
    title_w, _, _ = _text_size('ANPR', _FONT_BOLD, title_scale, 1)
    _put_text(image, 'ANPR', margin, base_y, _FONT_BOLD, title_scale, COLOR_TEXT)
    left_x = margin + title_w + 18

    # ---- right block: clock | fps ----
    fps_text = f'{display_fps:.1f} FPS'
    fps_w, _, _ = _text_size(fps_text, _FONT, small, 1)
    fps_x = max(left_x, w - fps_w - margin)
    _put_text(image, fps_text, fps_x, base_y, _FONT, small, COLOR_LOCKED)

    clock_text = _format_clock(elapsed_s)
    clock_w, _, _ = _text_size(clock_text, _FONT, small, 1)
    clock_x = fps_x - clock_w - 20
    right_limit = w - margin
    if clock_x > left_x + 40:
        _put_text(image, clock_text, clock_x, base_y, _FONT, small, COLOR_MUTED)
        right_limit = clock_x - 16
    else:
        right_limit = fps_x - 16

    # ---- counters ----
    stats = [
        ('IN VIEW', in_view_count, COLOR_TEXT),
        ('LOCKED', locked_count, COLOR_LOCKED),
        ('VERIFYING', verifying_count, COLOR_VERIFY),
    ]
    compact = [
        ('V', in_view_count, COLOR_TEXT),
        ('L', locked_count, COLOR_LOCKED),
        ('R', verifying_count, COLOR_VERIFY),
    ]

    def stats_width(items):
        total = 0
        for name, value, _ in items:
            nw, _, _ = _text_size(name, _FONT, small * 0.86, 1)
            vw, _, _ = _text_size(str(value), _FONT_BOLD, small, 1)
            total += nw + 6 + vw + 20
        return total - 20

    items = stats if left_x + stats_width(stats) <= right_limit else compact
    x = left_x
    if left_x + stats_width(items) <= right_limit:
        cv2.line(
            image, (left_x - 9, 12), (left_x - 9, STATUS_BAR_H - 12),
            COLOR_RULE, 1, cv2.LINE_AA
        )
        for name, value, color in items:
            nw, _, _ = _text_size(name, _FONT, small * 0.86, 1)
            _put_text(image, name, x, base_y, _FONT, small * 0.86, COLOR_MUTED)
            x += nw + 6
            vw, _, _ = _text_size(str(value), _FONT_BOLD, small, 1)
            _put_text(image, str(value), x, base_y, _FONT_BOLD, small, color)
            x += vw + 20

        # ---- source name in whatever space is left ----
        if source_name:
            avail = right_limit - x - 6
            if avail >= 70:
                text = _fit_text(source_name, _FONT, small * 0.9, avail)
                if text:
                    _put_text(
                        image, text, x + 6, base_y, _FONT, small * 0.9, COLOR_DIM
                    )

    # ---- progress line (files only) ----
    cv2.line(
        image, (0, STATUS_BAR_H), (w, STATUS_BAR_H), COLOR_RULE, 1, cv2.LINE_AA
    )
    if progress is not None:
        track_top = STATUS_BAR_H - 3
        cv2.rectangle(image, (0, track_top), (w, STATUS_BAR_H - 1), COLOR_TRACK, -1)
        filled = int(round(w * max(0.0, min(1.0, progress))))
        if filled > 0:
            cv2.rectangle(
                image, (0, track_top), (filled, STATUS_BAR_H - 1),
                COLOR_LOCKED, -1
            )


def draw_results_panel(image, rows, total_count):
    """Locked-plate list (top-left). rows = (id, plate, reads, in_view)."""
    h, w = image.shape[:2]

    if not rows:
        return

    scale = max(0.70, min(1.6, min(w / 1280.0, h / 720.0)))

    margin = max(8, int(10 * scale))
    pad = max(10, int(12 * scale))
    header_h = int(34 * scale)
    row_h = int(30 * scale)
    panel_w = min(max(240, int(320 * scale)), max(240, int(w * 0.46)))
    panel_h = header_h + len(rows) * row_h + int(6 * scale)

    x0 = margin
    y0 = STATUS_BAR_H + margin
    x1 = min(w - margin, x0 + panel_w)
    y1 = min(h - margin, y0 + panel_h)

    _blend_rect(image, x0, y0, x1, y1, COLOR_DARK, 0.88)
    cv2.rectangle(image, (x0, y0), (x0 + 2, y1), COLOR_LOCKED, -1)

    # ---- header ----
    head_scale = 0.44 * scale
    head_thick = 1
    head_y = y0 + int(header_h * 0.64)
    _put_text(
        image, 'LOCKED PLATES', x0 + pad, head_y, _FONT, head_scale,
        COLOR_TEXT, head_thick
    )
    count_text = f'{total_count} TOTAL'
    count_w, _, _ = _text_size(count_text, _FONT, head_scale * 0.88, 1)
    _put_text(
        image, count_text, x1 - count_w - pad, head_y, _FONT, head_scale * 0.88,
        COLOR_MUTED
    )
    cv2.line(
        image, (x0 + pad, y0 + header_h), (x1 - pad, y0 + header_h),
        COLOR_RULE, 1, cv2.LINE_AA
    )

    # ---- rows ----
    plate_scale = 0.56 * scale
    id_scale = 0.40 * scale
    reads_scale = 0.36 * scale
    dot_r = max(3, int(4 * scale))
    id_x = x0 + pad + dot_r * 2 + int(8 * scale)
    plate_x = id_x + int(40 * scale)

    for idx, (tid, plate, reads, in_view) in enumerate(rows):
        y = y0 + header_h + idx * row_h + int(row_h * 0.70)
        if y > y1 - 2:
            break

        dot_color = COLOR_LOCKED if in_view else COLOR_DIM
        cv2.circle(
            image, (x0 + pad + dot_r, y - int(6 * scale)), dot_r, dot_color,
            -1, cv2.LINE_AA
        )
        _put_text(image, f'#{tid}', id_x, y, _FONT, id_scale, COLOR_MUTED)

        reads_text = f'{reads}R'
        reads_w, _, _ = _text_size(reads_text, _FONT, reads_scale, 1)
        reads_x = x1 - reads_w - pad
        _put_text(image, reads_text, reads_x, y, _FONT, reads_scale, COLOR_DIM)

        plate_text = _fit_text(
            plate, _FONT_BOLD, plate_scale, reads_x - plate_x - int(8 * scale)
        )
        _put_text(
            image, plate_text, plate_x, y, _FONT_BOLD, plate_scale,
            COLOR_TEXT if in_view else COLOR_MUTED
        )


def render_size_for(width, height):
    """Preview/output size that respects portrait vs landscape sources."""
    if width >= height:
        max_w, max_h = RENDER_MAX_LONG_SIDE, RENDER_MAX_SHORT_SIDE
    else:
        max_w, max_h = RENDER_MAX_SHORT_SIDE, RENDER_MAX_LONG_SIDE

    scale = min(1.0, max_w / float(width), max_h / float(height))
    render_w = max(2, int(round(width * scale)))
    render_h = max(2, int(round(height * scale)))

    # Even dimensions are the safest for the mp4 encoder.
    return render_w - (render_w % 2), render_h - (render_h % 2)


def setup_preview_window(window_name, frame_w, frame_h):
    """Create a preview window with EXACTLY the video's aspect ratio.

    The window is sized from the frame so vertical videos stay vertical.
    """
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    screen_w, screen_h = 1600, 900
    try:
        import ctypes
        user32 = ctypes.windll.user32
        screen_w = int(user32.GetSystemMetrics(0))
        screen_h = int(user32.GetSystemMetrics(1))
    except Exception:
        pass

    max_w = max(320, int(screen_w * 0.90))
    max_h = max(240, int(screen_h * 0.82))

    fit = min(max_w / float(frame_w), max_h / float(frame_h))
    win_w = max(160, int(round(frame_w * fit)))
    win_h = max(120, int(round(frame_h * fit)))

    cv2.resizeWindow(window_name, win_w, win_h)

    try:
        cv2.moveWindow(
            window_name,
            max(0, (screen_w - win_w) // 2),
            max(0, (screen_h - win_h) // 2),
        )
    except Exception:
        pass


def draw_overlay(base, src_shape, boxes, display_fps, frame_number=0,
                 video_fps=30.0, progress=None, source_name=''):
    """Render the ANPR UI onto a copy of the preview-size frame.

    No OCR/consensus work happens here: plate state is read from the cache that
    is refreshed when OCR results arrive. Only the DRAWN box is smoothed.
    """
    output = base.copy()
    out_h, out_w = output.shape[:2]
    src_h, src_w = src_shape[:2]
    sx = out_w / float(max(1, src_w))
    sy = out_h / float(max(1, src_h))
    unit = max(out_w, out_h) / 1280.0
    video_fps = max(1.0, float(video_fps))

    in_view_count = 0
    locked_count = 0
    verifying_count = 0
    visible_locked = set()

    for item in boxes:
        tid = int(item['tracker_id'])
        plate, _score, state, reads, valid, stable = get_display_view(tid)

        if not (valid and state in ('VERIFYING', 'LOCKED')):
            continue

        raw_box = (
            item['x1'] * sx, item['y1'] * sy,
            item['x2'] * sx, item['y2'] * sy,
        )
        fx1, fy1, fx2, fy2 = _box_smoother.smooth(
            tid, frame_number, video_fps, raw_box, unit
        )

        # Clamp AFTER filtering so the filter state never sees the clamp.
        x1 = min(max(0.0, fx1), out_w - 2.0)
        y1 = min(max(0.0, fy1), out_h - 2.0)
        x2 = min(max(x1 + 1.0, fx2), out_w - 1.0)
        y2 = min(max(y1 + 1.0, fy2), out_h - 1.0)

        in_view_count += 1
        draw_corner_box(output, x1, y1, x2, y2, stable=stable)

        if stable:
            locked_count += 1
            visible_locked.add(tid)
            _locked_log[tid] = (plate, reads)
            state_text = 'LOCKED'
            accent = COLOR_LOCKED
        else:
            verifying_count += 1
            state_text = 'VERIFYING'
            accent = COLOR_VERIFY

        draw_label(
            output,
            plate,
            state_text,
            x1,
            y1,
            y2,
            min_top=STATUS_BAR_H + 4,
            width_limit=max(180, min(UI_LABEL_MAX_WIDTH, out_w - 24)),
            accent=accent,
        )

    # Side panel: most recently locked plates first (in view or already gone).
    # The same plate locked under two track ids (a fast vehicle whose track was
    # split) is listed once.
    panel_rows = []
    seen_plates = set()
    for tid in list(_locked_log.keys())[::-1]:
        plate, reads = _locked_log[tid]
        view_plate, _s, _st, view_reads, _v, view_stable = get_display_view(tid)
        if view_stable and view_plate:
            plate, reads = view_plate, view_reads
        plate_key = clean_plate(plate)
        if plate_key in seen_plates:
            continue
        seen_plates.add(plate_key)
        panel_rows.append((tid, plate, reads, tid in visible_locked))
        if len(panel_rows) >= PANEL_MAX_ROWS:
            break
    total_unique = len({clean_plate(p) for p, _r in _locked_log.values()})

    if frame_number % 60 == 0:
        _box_smoother.prune(frame_number)

    draw_status_bar(
        output, display_fps, in_view_count, locked_count, verifying_count,
        elapsed_s=frame_number / video_fps, progress=progress,
        source_name=source_name,
    )
    draw_results_panel(output, panel_rows, total_unique)

    return output


# ============================================================
# FRAME READER (decode in its own thread)
# ============================================================

class FrameReader(threading.Thread):
    """Decodes frames in the background so decode overlaps with detect/draw.

    File sources: blocking queue, no frame is ever dropped.
    Live sources: the queue keeps only the newest frames (low latency).
    """

    def __init__(self, cap, live):
        super().__init__(daemon=True)
        self.cap = cap
        self.live = live
        self.q = queue.Queue(maxsize=2 if live else 6)

    def run(self):
        try:
            while not STOP_EVENT.is_set():
                ok, frame = self.cap.read()

                if not ok or frame is None:
                    break

                if self.live:
                    while self.q.full():
                        try:
                            self.q.get_nowait()
                        except queue.Empty:
                            break
                    try:
                        self.q.put_nowait(frame)
                    except queue.Full:
                        pass
                else:
                    while not STOP_EVENT.is_set():
                        try:
                            self.q.put(frame, timeout=0.1)
                            break
                        except queue.Full:
                            continue
        finally:
            # End-of-stream marker.
            while not STOP_EVENT.is_set():
                try:
                    self.q.put(None, timeout=0.1)
                    break
                except queue.Full:
                    if self.live:
                        try:
                            self.q.get_nowait()
                        except queue.Empty:
                            pass

    def next(self):
        while True:
            try:
                return self.q.get(timeout=0.5)
            except queue.Empty:
                if STOP_EVENT.is_set() or not self.is_alive():
                    try:
                        return self.q.get_nowait()
                    except queue.Empty:
                        return None


def open_capture(path):
    cap = None

    if USE_HW_DECODE and not isinstance(path, int):
        try:
            cap = cv2.VideoCapture(
                path,
                cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY],
            )
            if not cap.isOpened():
                cap.release()
                cap = None
        except Exception:
            cap = None

    if cap is None:
        cap = cv2.VideoCapture(path)

    return cap


def is_live_source(path):
    if isinstance(path, int):
        return True
    return str(path).lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))


# ============================================================
# ASYNCHRONOUS VIDEO WRITER
# ============================================================

write_queue = queue.Queue(maxsize=48)


def video_writer_worker(writer, output_width, output_height):
    # Encoding runs in its own thread so it never stalls the display loop.
    while True:
        item = write_queue.get()
        try:
            if item is None:
                return
            if item.shape[1] != output_width or item.shape[0] != output_height:
                item = cv2.resize(
                    item,
                    (output_width, output_height),
                    interpolation=cv2.INTER_AREA,
                )
            writer.write(item)
        finally:
            write_queue.task_done()


# ============================================================
# MAIN
# ============================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Real-time Indian ANPR: detect, track and read number plates "
            "in a video."
        ),
        epilog='Example:  python .\\scripts\\main.py "your_video_name.mp4"',
    )
    parser.add_argument(
        "video",
        help="Video file, camera index (e.g. 0) or rtsp:// URL.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Folder that receives one sub-folder per run "
             "(default: <project>/outputs).",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Do not open the live preview window (faster batch run).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Run the detector on every Nth frame (default: automatic).",
    )
    return parser.parse_args()


def project_root():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.basename(script_dir).lower() == "scripts":
        return os.path.dirname(script_dir)
    return script_dir


def resolve_video_source(arg):
    """Return (source, display_name, file_label) for the command-line input."""
    text = str(arg).strip().strip('"').strip("'")

    if text.isdigit():
        return int(text), f"Camera {text}", f"camera{text}"

    if text.lower().startswith(("rtsp://", "rtmp://", "http://", "https://")):
        return text, "Network stream", "stream"

    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        text,
        os.path.join(script_dir, text),
        os.path.join(project_root(), text),
    ]

    for candidate in candidates:
        if os.path.isfile(candidate):
            path = os.path.abspath(candidate)
            name = os.path.basename(path)
            stem = os.path.splitext(name)[0]
            label = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "video"
            return path, name, label

    tried = "\n  ".join(os.path.abspath(c) for c in candidates)
    raise SystemExit(
        f"\nVideo not found: {text}\nLooked in:\n  {tried}\n"
    )


def create_run_directory(label, output_dir=None):
    """A fresh folder for every run: outputs/<video>_<date>_<time>[_n]."""
    base = output_dir or os.path.join(project_root(), "outputs")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{label}_{stamp}"

    path = os.path.join(base, name)
    counter = 2
    while os.path.exists(path):
        path = os.path.join(base, f"{name}_{counter}")
        counter += 1

    os.makedirs(path)
    return path


def make_tracker():
    """Create ByteTrack, printing its parameters so they can be tuned.

    TRACKER_KWARGS (see the configuration block) is filtered against the
    installed version's real signature, so an unsupported name is ignored
    instead of crashing.
    """
    try:
        import inspect
        params = inspect.signature(ByteTrackTracker.__init__).parameters
        shown = ", ".join(
            f"{name}={'?' if p.default is inspect.Parameter.empty else p.default}"
            for name, p in params.items()
            if name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        )
        print(f"ByteTrack parameters: {shown}")
        kwargs = {k: v for k, v in TRACKER_KWARGS.items() if k in params}
        ignored = [k for k in TRACKER_KWARGS if k not in params]
        if kwargs:
            print(f"ByteTrack overrides applied: {kwargs}")
        if ignored:
            print(f"ByteTrack overrides ignored (not supported): {ignored}")
        return ByteTrackTracker(**kwargs)
    except Exception as exc:
        print(f"ByteTrack default construction ({exc})")
        return ByteTrackTracker()


def main():
    global ocr_worker_process
    global ocr_connection
    global VIDEO_PATH, OUTPUT_PATH, RESULTS_PATH, SOURCE_NAME
    global SHOW_PREVIEW, DETECT_STRIDE
    global TRACK_RAW_ID_MAX_GAP, _ACTIVE_STRIDE

    args = parse_arguments()

    VIDEO_PATH, SOURCE_NAME, run_label = resolve_video_source(args.video)
    run_dir = create_run_directory(run_label, args.output_dir)
    OUTPUT_PATH = os.path.join(run_dir, "anpr_output.mp4")
    RESULTS_PATH = os.path.join(run_dir, "final_plates.json")

    if args.no_preview:
        SHOW_PREVIEW = False
    if args.stride is not None and args.stride > 0:
        DETECT_STRIDE = args.stride

    print(f"Input      : {SOURCE_NAME}")
    print(f"Run folder : {run_dir}")

    print()
    print("=" * 70)
    print("REAL-TIME ANPR")
    print("GPU DETECTOR + BYTE TRACK + SOURCE-BOUND OCR")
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

    tracker = make_tracker()

    print("Tracker loaded successfully!")

    # --------------------------------------------------------
    # OCR subprocess
    # --------------------------------------------------------

    ocr_worker_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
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

    print(f"OCR subprocess started on {ocr_host}:{ocr_port}")
    print("Waiting for OCR worker connection...")

    ocr_connection = ocr_listener.accept()

    print("OCR worker connected.")

    ocr_listener.close()

    # --------------------------------------------------------
    # Video
    # --------------------------------------------------------

    live = is_live_source(VIDEO_PATH)
    cap = open_capture(VIDEO_PATH)

    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0 or fps > 240:
        fps = 30.0

    stride = DETECT_STRIDE if DETECT_STRIDE and DETECT_STRIDE > 0 else max(
        1, int(round(fps / 30.0))
    )

    # Track-association thresholds are measured in source frames; make the
    # raw-ID continuity window follow the detector stride.
    _ACTIVE_STRIDE = stride
    TRACK_RAW_ID_MAX_GAP = max(TRACK_RAW_ID_MAX_GAP, 2 * stride)

    print()
    print(f"Video FPS: {fps:.2f}")
    print(f"Detector runs on every {stride} frame(s)")
    print(f"Source: {'LIVE' if live else 'FILE'}")
    print()

    total_frames = 0
    if not live:
        try:
            total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        except Exception:
            total_frames = 0
    source_name = SOURCE_NAME

    reader = FrameReader(cap, live)
    reader.start()

    first_frame = reader.next()

    if first_frame is None:
        STOP_EVENT.set()
        cap.release()
        raise RuntimeError(f"Could not read any frame from: {VIDEO_PATH}")

    # Dimensions come from the first DECODED frame (not from the container
    # properties), so rotated/portrait phone videos are handled correctly.
    src_h, src_w = first_frame.shape[:2]
    render_w, render_h = render_size_for(src_w, src_h)

    print(f"Resolution: {src_w}x{src_h}  ->  render {render_w}x{render_h}")
    print()

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out = cv2.VideoWriter(
        OUTPUT_PATH,
        fourcc,
        fps,
        (render_w, render_h),
    )

    if not out.isOpened():
        STOP_EVENT.set()
        cap.release()
        raise RuntimeError("Could not create output video.")

    writer_thread = threading.Thread(
        target=video_writer_worker,
        args=(out, render_w, render_h),
        daemon=True,
    )
    writer_thread.start()

    # --------------------------------------------------------
    # Detector thread
    # --------------------------------------------------------

    detector_thread = threading.Thread(
        target=inference_worker,
        args=(model, tracker, ocr_connection),
        daemon=True,
    )
    detector_thread.start()

    # --------------------------------------------------------
    # Main video loop
    # --------------------------------------------------------

    frame_number = 0
    start_time = time.perf_counter()
    last_report_time = start_time
    last_frame_time = start_time
    fps_ema = 0.0
    ended_naturally = False

    if SHOW_PREVIEW:
        setup_preview_window("REAL-TIME ANPR", render_w, render_h)

    frame = first_frame

    try:
        while frame is not None:
            loop_start = time.perf_counter()
            frame_number += 1

            # One resize of the 4K frame; the detector input is derived from
            # this smaller frame, and the same frame is the drawing canvas.
            if frame.shape[1] != render_w or frame.shape[0] != render_h:
                base = cv2.resize(
                    frame, (render_w, render_h), interpolation=cv2.INTER_AREA
                )
            else:
                base = frame
            t_resize = time.perf_counter()
            TIMER.add('resize', t_resize - loop_start)

            boxes = get_boxes(frame_number)

            # ------------------------------------------------
            # Asynchronous detector submission.
            # FILE: blocking hand-off, so ByteTrack sees every Nth frame in
            #       order and no frame is silently dropped.
            # LIVE: drop the frame if the detector is busy (low latency).
            # ------------------------------------------------
            if (frame_number - 1) % stride == 0:
                item = (frame_number, frame, base)

                if live:
                    try:
                        detection_queue.put_nowait(item)
                    except queue.Full:
                        pass
                else:
                    while not STOP_EVENT.is_set() and detector_thread.is_alive():
                        try:
                            detection_queue.put(item, timeout=0.05)
                            break
                        except queue.Full:
                            continue
            t_submit = time.perf_counter()
            TIMER.add('det_wait', t_submit - t_resize)

            # ------------------------------------------------
            # Collect OCR results that have completed.
            # ------------------------------------------------
            while ocr_connection.poll():
                try:
                    request_id, tracker_id, text, score = ocr_connection.recv()
                    add_ocr_result(request_id, tracker_id, text, score)
                except (EOFError, OSError):
                    STOP_EVENT.set()
                    break

            # Vehicles that have left the scene: lock their best plate only if
            # it passes the strict lock check (otherwise logged UNVERIFIED).
            if frame_number % 10 == 0:
                finalize_departed_tracks(frame_number)

            now = time.perf_counter()
            dt = max(now - last_frame_time, 1e-6)
            last_frame_time = now
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema == 0.0 else 0.92 * fps_ema + 0.08 * inst_fps

            t_draw0 = time.perf_counter()
            progress = (
                min(1.0, frame_number / float(total_frames))
                if total_frames > 0 else None
            )
            display = draw_overlay(
                base, frame.shape, boxes, fps_ema,
                frame_number=frame_number, video_fps=fps,
                progress=progress, source_name=source_name,
            )
            TIMER.add('draw', time.perf_counter() - t_draw0)

            if SHOW_PREVIEW:
                t_show0 = time.perf_counter()
                cv2.imshow("REAL-TIME ANPR", display)
                key = cv2.waitKey(1) & 0xFF
                TIMER.add('show', time.perf_counter() - t_show0)

                if key in (ord("q"), ord("Q"), 27):
                    print("\nStopping...")
                    break

            # Encoding happens in the writer thread.
            if live:
                try:
                    write_queue.put_nowait(display)
                except queue.Full:
                    pass
            else:
                while not STOP_EVENT.is_set():
                    try:
                        write_queue.put(display, timeout=0.1)
                        break
                    except queue.Full:
                        continue

            if now - last_report_time >= 2.0:
                with ocr_request_meta_lock:
                    pending = len(ocr_request_meta)

                detector_frame_id = get_detector_frame_id()
                detector_lag = (
                    frame_number - detector_frame_id
                    if detector_frame_id >= 0
                    else -1
                )

                print(
                    f"Frame {frame_number} | "
                    f"Tracked: {len(boxes)} | "
                    f"OCR Pending: {pending} | "
                    f"FPS: {fps_ema:.1f} | "
                    f"Detector Lag: {detector_lag} | "
                    f"{TIMER.report()}",
                    flush=True,
                )

                last_report_time = now

            t_read0 = time.perf_counter()
            frame = reader.next()
            TIMER.add('decode_wait', time.perf_counter() - t_read0)

            if frame is None:
                ended_naturally = True

    except KeyboardInterrupt:
        print("\nInterrupted by user.")

    finally:
        # Let the detector finish the frames already handed to it, so the last
        # vehicles are still read when the video ends.
        if ended_naturally:
            deadline = time.time() + 5.0
            while detection_queue.unfinished_tasks > 0 and time.time() < deadline:
                time.sleep(0.02)

        STOP_EVENT.set()

        # Give already-submitted OCR jobs a short opportunity to finish.
        # This improves the final consensus without slowing normal frames.
        if ocr_connection is not None:
            drain_deadline = time.time() + 4.0

            while time.time() < drain_deadline:
                try:
                    while ocr_connection.poll():
                        request_id, track_id, text, score = ocr_connection.recv()
                        add_ocr_result(request_id, track_id, text, score)
                except (EOFError, OSError):
                    break

                with ocr_request_meta_lock:
                    pending_now = len(ocr_request_meta)

                if pending_now <= 0:
                    break

                time.sleep(0.02)

            try:
                ocr_connection.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass

        detector_thread.join(timeout=3)
        reader.join(timeout=2)

        # Drain queued output frames, then stop the writer.
        try:
            write_queue.join()
            write_queue.put_nowait(None)
            writer_thread.join(timeout=10)
        except Exception:
            pass

        if ocr_worker_process is not None:
            try:
                if ocr_worker_process.poll() is None:
                    ocr_worker_process.terminate()
                    ocr_worker_process.wait(timeout=3)
            except Exception:
                pass

        cap.release()
        out.release()
        if SHOW_PREVIEW:
            cv2.destroyAllWindows()

    # Last chance: every vehicle still VERIFYING gets the strict exit check.
    finalize_departed_tracks(frame_number, force=True)

    elapsed = max(time.perf_counter() - start_time, 1e-6)
    print()
    print(
        f"Processed {frame_number} frames in {elapsed:.1f}s "
        f"({frame_number / elapsed:.1f} FPS average)"
    )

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
                f"Plate ID {tracker_id}: "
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


def save_final_results():
    """Finalise OCR history after processing, without touching live processing.

    Uses the plate that survived live stabilisation when it exists (the live
    lock is quality-aware); otherwise the complete-history scorer is used and
    its result must pass the strict _lock_check(). Anything that fails is
    written to unverified_plates.json instead of final_plates.json.
    """
    final_results = {}
    unverified = {}

    with ocr_lock:
        histories = {
            int(track_id): list(items)
            for track_id, items in ocr_results.items()
            if items
        }

    for track_id, results in histories.items():
        with display_state_lock:
            live_locked = str(
                display_states.get(track_id, {}).get('locked_plate', '')
            )
            live_locked_score = float(
                display_states.get(track_id, {}).get('locked_score', 0.0)
            )

        if live_locked and _display_plate_is_valid(live_locked):
            plate = clean_plate(live_locked)
            evidence = max(live_locked_score, 0.0)
        else:
            plate, evidence = get_best_plate(results)
            ok, reason = _lock_check(results, plate)
            if not ok:
                if plate:
                    unverified[str(track_id)] = {
                        'best_guess': plate, 'reads': len(results), 'reason': reason,
                    }
                continue

        if not plate:
            continue

        scores = [
            float(item.get('score', 0.0))
            for item in results
            if item.get('plate')
        ]
        average_score = (
            sum(scores) / len(scores)
            if scores else 0.0
        )

        final_results[str(track_id)] = {
            'plate': plate,
            'validated': True,
            'average_score': float(average_score),
            'evidence_score': float(evidence),
            'reads': len(results),
            'ocr_history': [
                {
                    'plate': clean_plate(item.get('plate', '')),
                    'score': float(item.get('score', 0.0)),
                    'source_frame': int(item.get('source_frame', -1)),
                }
                for item in results
            ],
        }

    # A fast vehicle whose track split and whose reads were pooled would show
    # up twice with the same plate; keep the track with the most reads.
    for tid_a in sorted(final_results, key=lambda k: -final_results[k]['reads']):
        if tid_a not in final_results:
            continue
        for tid_b in list(final_results):
            if tid_b == tid_a:
                continue
            if (
                final_results[tid_b]['plate'] == final_results[tid_a]['plate']
                and frozenset((int(tid_a), int(tid_b))) in pooled_links
            ):
                del final_results[tid_b]

    # Save beside main.py so the JSON lands in a stable, writable location
    # regardless of the current working directory.
    try:
        results_dir = os.path.dirname(RESULTS_PATH)
        if results_dir:
            os.makedirs(results_dir, exist_ok=True)

        temp_path = RESULTS_PATH + ".tmp"
        with open(temp_path, 'w', encoding='utf-8') as f:
            json.dump(final_results, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())

        os.replace(temp_path, RESULTS_PATH)
        print(f"Final results saved successfully: {RESULTS_PATH}")

        if unverified:
            with open(os.path.join(results_dir, 'unverified_plates.json'), 'w', encoding='utf-8') as f:
                json.dump(unverified, f, indent=2, ensure_ascii=False)
            print(f"Unverified plates saved: {len(unverified)} entries")
    except (OSError, TypeError, ValueError) as exc:
        print(f"Could not save final results: {exc}")

    return final_results


if __name__ == "__main__":
    main()