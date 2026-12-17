"""
One-time updater for scripts/main.py

    python apply_ui_update.py scripts\\main.py

What it does (everything else in main.py is left byte-for-byte untouched):
  1. Video is read from the command line:  python .\\scripts\\main.py "video.mp4"
  2. Every run writes to its own folder:   outputs/<video>_<date>_<time>/
  3. Drawn boxes are smoothed (One-Euro filter) so they stop vibrating
  4. New preview interface (status bar, plate labels, locked-plates panel)

A backup of the original file is saved as main.py.bak before anything changes.
"""

import os
import shutil
import sys
from datetime import datetime


# ------------------------------------------------------------------
# New code blocks
# ------------------------------------------------------------------

IMPORT_OS_OLD = "import os\nimport re\nimport cv2\n"
IMPORT_OS_NEW = "import os\nimport re\nimport cv2\nimport math\n"

IMPORT_SUB_OLD = "import subprocess\nfrom collections import defaultdict\n"
IMPORT_SUB_NEW = (
    "import subprocess\n"
    "import argparse\n"
    "from datetime import datetime\n"
    "from collections import defaultdict\n"
)

CONFIG_OLD = '''VIDEO_PATH = "provid.mp4"  # file path, camera index (0), or rtsp:// url
OUTPUT_PATH = "anpr_realtime_output.mp4"
RESULTS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "final_plates.json"
)
'''

CONFIG_NEW = '''# Filled in at start-up from the command line (see parse_arguments()):
#   python .\\scripts\\main.py "your_video_name.mp4"
# Every run gets its own folder:  outputs/<video>_<date>_<time>/
VIDEO_PATH = None
OUTPUT_PATH = None
RESULTS_PATH = None
SOURCE_NAME = ""
'''

# ------------------------------------------------------------------
# Region 1: everything from draw_corner_box() up to render_size_for()
# ------------------------------------------------------------------

REGION1_START = "def draw_corner_box(image, x1, y1, x2, y2, stable=True):"
REGION1_END = "def render_size_for(width, height):"

REGION1_NEW = r'''# ============================================================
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
# (used by the side panel). Only touched by the render loop.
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


'''

# ------------------------------------------------------------------
# Region 2: draw_overlay() (up to the FRAME READER section)
# ------------------------------------------------------------------

REGION2_START = "def draw_overlay(base, src_shape, boxes, display_fps):"
REGION2_END = (
    "# ============================================================\n"
    "# FRAME READER (decode in its own thread)"
)

REGION2_NEW = r'''def draw_overlay(base, src_shape, boxes, display_fps, frame_number=0,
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
    panel_rows = []
    for tid in list(_locked_log.keys())[-PANEL_MAX_ROWS:][::-1]:
        plate, reads = _locked_log[tid]
        view_plate, _s, _st, view_reads, _v, view_stable = get_display_view(tid)
        if view_stable and view_plate:
            plate, reads = view_plate, view_reads
        panel_rows.append((tid, plate, reads, tid in visible_locked))

    if frame_number % 60 == 0:
        _box_smoother.prune(frame_number)

    draw_status_bar(
        output, display_fps, in_view_count, locked_count, verifying_count,
        elapsed_s=frame_number / video_fps, progress=progress,
        source_name=source_name,
    )
    draw_results_panel(output, panel_rows, len(_locked_log))

    return output


'''

# ------------------------------------------------------------------
# main(): command line, per-run folder, new draw call
# ------------------------------------------------------------------

MAIN_OLD = (
    "def main():\n"
    "    global ocr_worker_process\n"
    "    global ocr_connection\n"
)

MAIN_NEW = r'''def parse_arguments():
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


def main():
    global ocr_worker_process
    global ocr_connection
    global VIDEO_PATH, OUTPUT_PATH, RESULTS_PATH, SOURCE_NAME
    global SHOW_PREVIEW, DETECT_STRIDE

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
'''

READER_OLD = "    reader = FrameReader(cap, live)\n    reader.start()\n"
READER_NEW = r'''    total_frames = 0
    if not live:
        try:
            total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        except Exception:
            total_frames = 0
    source_name = SOURCE_NAME

    reader = FrameReader(cap, live)
    reader.start()
'''

DRAW_OLD = "display = draw_overlay(base, frame.shape, boxes, fps_ema)"
DRAW_NEW = (
    "progress = (\n"
    "                min(1.0, frame_number / float(total_frames))\n"
    "                if total_frames > 0 else None\n"
    "            )\n"
    "            display = draw_overlay(\n"
    "                base, frame.shape, boxes, fps_ema,\n"
    "                frame_number=frame_number, video_fps=fps,\n"
    "                progress=progress, source_name=source_name,\n"
    "            )"
)

KEY_OLD = 'if key == ord("q"):'
KEY_NEW = 'if key in (ord("q"), ord("Q"), 27):'


# ------------------------------------------------------------------
# Patch engine
# ------------------------------------------------------------------

def replace_once(src, old, new, label):
    count = src.count(old)
    if count != 1:
        raise SystemExit(
            f"\nCould not patch '{label}': expected 1 match, found {count}.\n"
            "main.py differs from the version this updater was written for.\n"
            "Nothing was changed.\n"
        )
    return src.replace(old, new)


def replace_region(src, start_marker, end_marker, new_text, label):
    if src.count(start_marker) != 1:
        raise SystemExit(
            f"\nCould not locate start of '{label}'. Nothing was changed.\n"
        )
    start = src.index(start_marker)
    end = src.find(end_marker, start)
    if end < 0:
        raise SystemExit(
            f"\nCould not locate end of '{label}'. Nothing was changed.\n"
        )
    return src[:start] + new_text.rstrip("\n") + "\n\n\n" + src[end:]


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.join("scripts", "main.py")

    if not os.path.isfile(target):
        raise SystemExit(
            f"\nFile not found: {target}\n"
            "Usage: python apply_ui_update.py scripts\\main.py\n"
        )

    with open(target, "r", encoding="utf-8-sig") as handle:
        src = handle.read()

    if "class BoxSmoother" in src:
        raise SystemExit("\nThis main.py has already been updated.\n")

    src = replace_once(src, IMPORT_OS_OLD, IMPORT_OS_NEW, "imports (math)")
    src = replace_once(src, IMPORT_SUB_OLD, IMPORT_SUB_NEW, "imports (argparse)")
    src = replace_once(src, CONFIG_OLD, CONFIG_NEW, "video/output configuration")
    src = replace_region(
        src, REGION1_START, REGION1_END, REGION1_NEW, "drawing helpers"
    )
    src = replace_region(
        src, REGION2_START, REGION2_END, REGION2_NEW, "draw_overlay"
    )
    src = replace_once(src, MAIN_OLD, MAIN_NEW, "main() start")
    src = replace_once(src, READER_OLD, READER_NEW, "frame reader setup")
    src = replace_once(src, DRAW_OLD, DRAW_NEW, "draw_overlay call")
    src = replace_once(src, KEY_OLD, KEY_NEW, "quit key")

    try:
        compile(src, target, "exec")
    except SyntaxError as exc:
        raise SystemExit(
            f"\nThe patched file failed the syntax check ({exc}).\n"
            "Nothing was changed.\n"
        )

    backup = target + ".bak"
    if os.path.exists(backup):
        backup = f"{target}.{datetime.now().strftime('%Y%m%d_%H%M%S')}.bak"
    shutil.copy2(target, backup)

    with open(target, "w", encoding="utf-8") as handle:
        handle.write(src)

    print(f"Updated : {target}")
    print(f"Backup  : {backup}")
    print('Run it  : python .\\scripts\\main.py "your_video_name.mp4"')


if __name__ == "__main__":
    main()