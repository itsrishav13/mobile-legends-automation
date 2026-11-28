"""
Auto-cook and auto-serve bot for the MOBA Restaurant mini-game (com.mobiin.gp).
Uses ADB for screen capture and touch input, plus OpenCV template matching
to detect customer orders and station states.
"""

import gzip
import subprocess
import struct
import threading
import time
import os
import argparse
import re
import cv2
import numpy as np
import pytesseract
try:
    from .train_station_model import FRYERS, GRILLS, OVENS, crop_patch, features as station_features
except ImportError:
    from train_station_model import FRYERS, GRILLS, OVENS, crop_patch, features as station_features


# ---------------------------------------------------------------------------
# Configuration (normalized to the 2400x1080 landscape game screen)
# ---------------------------------------------------------------------------
# Customer order bubble region (normalized). Scanning the full horizontal band
# handles shifted cards or different customer counts cleanly.
ORDER_BAND_X = (0.36, 0.84)
ORDER_BAND_Y = (0.12, 0.39)
ORDER_CARD_CLUSTER_DX = 0.060
ORDER_MATCH_DOWNSCALE = 0.5
ORDER_MATCH_SCALES = (0.94, 1.0)
ORDER_DETECTION_THRESHOLD = 0.84
ORDER_ITEM_THRESHOLDS = {
    "burger": 0.78,
    "chicken": 0.88,
    "cola": 0.84,
    "fries": 0.80,
    "icecream": 0.85,
    "pizza": 0.88,
}
ORDER_ICON_MIN_SEPARATION = 42

# Inner icon crop fractions (y0, x0, y1, x1) to strip card timer bars and
# excessive cream borders from order_templates/*.png so Rush cards match cleanly.
ORDER_TEMPLATE_CROPS = {
    "burger": (0.28, 0.16, 0.98, 0.98),
    "chicken": (0.05, 0.05, 0.95, 0.95),
    "cola": (0.08, 0.18, 0.92, 0.88),
    "fries": (0.48, 0.16, 0.98, 0.96),
    "icecream": (0.05, 0.24, 0.95, 0.88),
    "pizza": (0.20, 0.16, 0.92, 0.98),
}

# Fallback drag sources when a ready slot wasn't localized explicitly.
FOOD_OUTPUTS = {
    "burger": (0.580, 0.515),
    "chicken": (0.265, 0.525),
    "fries": (0.335, 0.525),
    "pizza": (0.480, 0.765),
    "cola": (0.184, 0.515),
    "icecream": (0.155, 0.855),
}

# Exact calibrated station tap coordinates (normalized landscape 2400x1080).
STATION_TAPS = {
    "raw_patty": (0.818, 0.825),
    "bun": (0.665, 0.765),
    "lettuce": (0.700, 0.525),
    "tomato": (0.702, 0.620),
    "raw_chicken": (0.242, 0.915),
    "raw_fries": (0.305, 0.915),
    "fryer_chicken": (0.255, 0.765),
    "fryer_fries": (0.315, 0.765),
    "pizza_onion": (0.422, 0.478),
    "pizza_sausage": (0.422, 0.600),
    "pizza_plate_1": (0.497, 0.515),
    "pizza_plate_2": (0.497, 0.630),
    "oven_1": (0.480, 0.765),
    "oven_2": (0.480, 0.835),
    "cola": (0.160, 0.360),
    "icecream_1": (0.123, 0.775),
    "icecream_2": (0.155, 0.765),
    "icecream_3": (0.188, 0.755),
}

# Full legacy/fallback tap sequence when --no-smart-cook is used.
COOKING_POINTS = (
    STATION_TAPS["pizza_onion"],
    STATION_TAPS["pizza_sausage"],
    STATION_TAPS["pizza_plate_1"],
    STATION_TAPS["pizza_onion"],
    STATION_TAPS["pizza_sausage"],
    STATION_TAPS["pizza_plate_2"],
    STATION_TAPS["oven_1"],
    STATION_TAPS["oven_2"],
    STATION_TAPS["raw_chicken"],
    STATION_TAPS["raw_fries"],
    STATION_TAPS["fryer_chicken"],
    STATION_TAPS["fryer_fries"],
    STATION_TAPS["raw_patty"],
    STATION_TAPS["bun"],
    STATION_TAPS["lettuce"],
    STATION_TAPS["tomato"],
    STATION_TAPS["cola"],
    STATION_TAPS["icecream_1"],
    STATION_TAPS["icecream_2"],
    STATION_TAPS["icecream_3"],
)

GRILL_POINTS = GRILLS
FRYER_POINTS = FRYERS
OVEN_POINTS = OVENS
STATION_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "station_model.npz")

# Fill initial starter stock once when a round begins.
# Never tap tomato/lettuce here before grilled patties are ready, so incomplete
# patty-less burgers are not placed on the serving tray.
STARTER_STOCK_TAPS = (
    (STATION_TAPS["bun"], 4),
    (STATION_TAPS["raw_patty"], 4),
    (STATION_TAPS["raw_chicken"], 1),
    (STATION_TAPS["raw_fries"], 1),
    (STATION_TAPS["pizza_onion"], 1),
    (STATION_TAPS["pizza_sausage"], 1),
    (STATION_TAPS["pizza_plate_1"], 1),
    (STATION_TAPS["pizza_onion"], 1),
    (STATION_TAPS["pizza_sausage"], 1),
    (STATION_TAPS["pizza_plate_2"], 1),
    (STATION_TAPS["cola"], 3),
    (STATION_TAPS["icecream_1"], 1),
    (STATION_TAPS["icecream_2"], 1),
    (STATION_TAPS["icecream_3"], 1),
)

TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
ORDER_TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "order_templates")
MATCH_THRESHOLD = 0.75
ACTION_DELAY = 0.04
TAP_INTERVAL_MS = 0
SWIPE_DURATION_MS = 180
TESSERACT_EXE = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_EXE):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE
ADB_EXE = r"C:\Program Files (x86)\pcsuite\adb_41\adb.exe"
if not os.path.exists(ADB_EXE):
    ADB_EXE = "adb"


# ---------------------------------------------------------------------------
# ADB Helpers
# ---------------------------------------------------------------------------
def _decode_raw_screencap(raw: bytes) -> np.ndarray | None:
    """Decode Android raw screencap RGBA payload into a BGR image."""
    if len(raw) < 16:
        return None
    w, h, _ = struct.unpack("<III", raw[:12])
    expected = w * h * 4
    if 0 < w <= 8192 and 0 < h <= 8192 and len(raw) >= expected + 12:
        payload = raw[len(raw) - expected:]
        rgba = np.frombuffer(payload, dtype=np.uint8).reshape((h, w, 4))
        return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    return None


def adb_screencap() -> np.ndarray:
    """Capture the Android screen via gzip-compressed raw screencap, with PNG/raw fallbacks."""
    proc_gz = subprocess.run(
        [ADB_EXE, "exec-out", "screencap | gzip -1"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc_gz.returncode == 0 and proc_gz.stdout:
        try:
            img = _decode_raw_screencap(gzip.decompress(proc_gz.stdout))
            if img is not None:
                return img
        except (OSError, EOFError, gzip.BadGzipFile):
            pass

    proc_png = subprocess.run(
        [ADB_EXE, "exec-out", "screencap", "-p"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc_png.returncode == 0 and proc_png.stdout:
        img_array = np.frombuffer(proc_png.stdout, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is not None:
            return img

    proc_raw = subprocess.run(
        [ADB_EXE, "exec-out", "screencap"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    img = _decode_raw_screencap(proc_raw.stdout)
    if img is None:
        raise RuntimeError("Failed to decode screenshot from ADB.")
    return img


def adb_tap(norm_x: float, norm_y: float, width: int, height: int) -> None:
    """Tap at normalized coordinates."""
    x = int(norm_x * width)
    y = int(norm_y * height)
    subprocess.run(
        [ADB_EXE, "shell", "input", "tap", str(x), str(y)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )


def adb_taps(points: list[tuple[float, float]] | tuple[tuple[float, float], ...],
             width: int, height: int, interval_ms: int = 0) -> None:
    """Tap each point in sequence in a single ADB shell call."""
    commands = []
    for norm_x, norm_y in points:
        x, y = int(norm_x * width), int(norm_y * height)
        commands.append(f"input tap {x} {y}")
    if commands:
        # Never pass 'sh -c' to adb shell (adb joins args unquoted and 'sh -c' eats cmd[0]).
        subprocess.run(
            [ADB_EXE, "shell", "; ".join(commands)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )


def adb_swipe(x1: float, y1: float, x2: float, y2: float, width: int, height: int, duration_ms: int = SWIPE_DURATION_MS) -> None:
    """Swipe/drag between two normalized coordinates."""
    px1, py1 = int(x1 * width), int(y1 * height)
    px2, py2 = int(x2 * width), int(y2 * height)
    subprocess.run(
        [ADB_EXE, "shell", "input", "swipe", str(px1), str(py1), str(px2), str(py2), str(duration_ms)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )


def adb_swipes(swipes: list[tuple[float, float, float, float]], width: int, height: int,
               duration_ms: int = SWIPE_DURATION_MS) -> None:
    """Execute multiple drag-to-customer swipes in a single ADB shell batch."""
    commands = []
    for x1, y1, x2, y2 in swipes:
        px1, py1 = int(x1 * width), int(y1 * height)
        px2, py2 = int(x2 * width), int(y2 * height)
        commands.append(f"input swipe {px1} {py1} {px2} {py2} {duration_ms}")
    if commands:
        subprocess.run(
            [ADB_EXE, "shell", "; ".join(commands)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )


# ---------------------------------------------------------------------------
# Template Loading & Matching
# ---------------------------------------------------------------------------
def load_templates(templates_dir: str, trim_borders: bool = True) -> dict:
    """Load food icon templates, optionally trimming card borders/timer bars."""
    templates = {}
    if not os.path.isdir(templates_dir):
        return templates
    for fname in os.listdir(templates_dir):
        if fname.lower().endswith((".png", ".jpg", ".jpeg")):
            key = os.path.splitext(fname)[0]
            path = os.path.join(templates_dir, fname)
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is not None:
                if trim_borders and key in ORDER_TEMPLATE_CROPS:
                    y0, x0, y1, x1 = ORDER_TEMPLATE_CROPS[key]
                    th, tw = img.shape[:2]
                    img = img[int(y0 * th):int(y1 * th), int(x0 * tw):int(x1 * tw)]
                templates[key] = img
    return templates


def detect_order_items(frame: np.ndarray, templates: dict, read_payout: bool = False) -> list[dict]:
    """Locate food icons across the order card band and group them per customer."""
    h, w = frame.shape[:2]
    x0, x1 = int(ORDER_BAND_X[0] * w), int(ORDER_BAND_X[1] * w)
    y0, y1 = int(ORDER_BAND_Y[0] * h), int(ORDER_BAND_Y[1] * h)
    band = frame[y0:y1, x0:x1]
    if band.size == 0:
        return []

    band_hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    ds = ORDER_MATCH_DOWNSCALE
    band_small = cv2.resize(band, (0, 0), fx=ds, fy=ds, interpolation=cv2.INTER_AREA) if ds < 1.0 else band
    bh, bw = band_hsv.shape[:2]
    found = []
    for name, template in templates.items():
        if float(np.std(template)) < 1.0:
            continue
        base_thresh = max(ORDER_ITEM_THRESHOLDS.get(name, ORDER_DETECTION_THRESHOLD), MATCH_THRESHOLD)
        for scale in ORDER_MATCH_SCALES:
            tw_full = max(12, int(template.shape[1] * scale))
            th_full = max(12, int(template.shape[0] * scale))
            tw = max(8, int(round(tw_full * ds)))
            th = max(8, int(round(th_full * ds)))
            if tw >= band_small.shape[1] or th >= band_small.shape[0]:
                continue
            resized = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
            response = cv2.matchTemplate(band_small, resized, cv2.TM_CCOEFF_NORMED)
            for _ in range(8):
                _, score, _, point = cv2.minMaxLoc(response)
                if score < base_thresh:
                    break
                bx = int(round((point[0] + tw * 0.5) / ds))
                by = int(round((point[1] + th * 0.5) / ds))
                cx = bx + x0
                cy = by + y0
                chk_patch = band_hsv[max(0, by - 32):min(bh, by + 32), max(0, bx - 32):min(bw, bx + 32)]
                chk_ratio = float(np.count_nonzero(
                    (chk_patch[:, :, 0] >= 38) & (chk_patch[:, :, 0] <= 85)
                    & (chk_patch[:, :, 1] >= 110) & (chk_patch[:, :, 2] >= 130)
                )) / max(1, chk_patch.shape[0] * chk_patch.shape[1]) if chk_patch.size else 0.0
                if chk_ratio < 0.12 and not any(
                    abs(hit["x"] - cx) < ORDER_ICON_MIN_SEPARATION
                    and abs(hit["y"] - cy) < ORDER_ICON_MIN_SEPARATION
                    and hit["item"] == name for hit in found
                ):
                    found.append({"item": name, "x": cx, "y": cy, "score": float(score)})
                cv2.rectangle(
                    response,
                    (max(0, point[0] - tw // 2), max(0, point[1] - th // 2)),
                    (min(response.shape[1] - 1, point[0] + tw // 2),
                     min(response.shape[0] - 1, point[1] + th // 2)),
                    -1,
                    thickness=-1,
                )

    # Suppress cross-template matches at the same icon location.
    unique = []
    for hit in sorted(found, key=lambda item: item["score"], reverse=True):
        if not any(abs(prev["x"] - hit["x"]) < ORDER_ICON_MIN_SEPARATION
                   and abs(prev["y"] - hit["y"]) < ORDER_ICON_MIN_SEPARATION for prev in unique):
            unique.append(hit)

    # Cluster detected icons horizontally into customer order cards.
    clusters: list[list[dict]] = []
    for hit in sorted(unique, key=lambda item: item["x"]):
        if not clusters or abs(hit["x"] - clusters[-1][0]["x"]) > ORDER_CARD_CLUSTER_DX * w:
            clusters.append([hit])
        else:
            clusters[-1].append(hit)

    groups = []
    for cluster in clusters:
        card_x = int(sum(item["x"] for item in cluster) / len(cluster))
        items_sorted = sorted(cluster, key=lambda item: item["y"])
        timer_fill, is_rush, payout = read_card_priority(frame, card_x, read_payout=read_payout)
        groups.append({
            "x": card_x,
            "items": items_sorted,
            "timer_fill": timer_fill,
            "is_rush": is_rush,
            "payout": payout,
        })
    return groups


def read_card_priority(frame: np.ndarray, icon_x: int, read_payout: bool = False) -> tuple[float, bool, int | None]:
    """Read timer bar fill, Rush status, and optionally numeric payout."""
    h, w = frame.shape[:2]
    # Narrow strip aligned strictly to the vertical patience bar (~41-58px left of icon center).
    bar_x0 = max(0, int(icon_x - 0.0242 * w))
    bar_x1 = max(bar_x0 + 2, int(icon_x - 0.0170 * w))
    bar = frame[int(0.13 * h):int(0.35 * h), bar_x0:bar_x1]
    is_rush = False
    if bar.size:
        hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, np.array([35, 110, 120]), np.array([88, 255, 255]))
        # Empty bar trough is H~21, S<=165, V<=185; filled yellow/orange/red has S>=185, V>=200.
        red1 = cv2.inRange(hsv, np.array([0, 185, 200]), np.array([18, 255, 255]))
        red2 = cv2.inRange(hsv, np.array([168, 185, 200]), np.array([180, 255, 255]))
        red = cv2.bitwise_or(red1, red2)
        min_px = 3 if bar.shape[1] >= 6 else 1
        active = cv2.bitwise_or(green, red)
        active_rows = int(np.count_nonzero(np.count_nonzero(active, axis=1) >= min_px))
        red_rows = int(np.count_nonzero(np.count_nonzero(red, axis=1) >= min_px))
        total_rows = max(1, bar.shape[0])
        fill = active_rows / total_rows
        if red_rows > active_rows * 0.6 and 0 < active_rows:
            is_rush = True
    else:
        fill = 1.0

    # Check the top Rush 10% red banner above the card as well.
    banner = frame[int(0.10 * h):int(0.14 * h), max(0, icon_x - 70):min(w, icon_x + 70)]
    if banner.size:
        bhsv = cv2.cvtColor(banner, cv2.COLOR_BGR2HSV)
        bred1 = cv2.inRange(bhsv, np.array([0, 170, 140]), np.array([10, 255, 255]))
        bred2 = cv2.inRange(bhsv, np.array([170, 170, 140]), np.array([180, 255, 255]))
        if np.count_nonzero(cv2.bitwise_or(bred1, bred2)) > banner.shape[0] * banner.shape[1] * 0.12:
            is_rush = True

    payout = None
    if read_payout:
        reward = frame[int(0.38 * h):int(0.42 * h), max(0, icon_x - 10):min(w, icon_x + 75)]
        if reward.size:
            gray = cv2.cvtColor(reward, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            try:
                text = pytesseract.image_to_string(
                    binary,
                    config="--psm 7 -c tessedit_char_whitelist=0123456789",
                    timeout=2.0,
                )
            except RuntimeError:
                text = ""
            numbers = re.findall(r"\d+", text)
            if numbers:
                payout = int(numbers[0])
    return float(fill), is_rush, payout


# ---------------------------------------------------------------------------
# Food Stock Tracking
# ---------------------------------------------------------------------------
class StockTracker:
    """Track ready-to-serve food counts and slot positions using HSV checks."""

    OUTPUT_SLOTS: dict[str, list[tuple[float, float]]] = {
        "burger": [
            (0.580, 0.515), (0.640, 0.515),
            (0.580, 0.600), (0.640, 0.600),
        ],
        "chicken": [(0.265, 0.525), (0.265, 0.618)],
        "fries": [(0.335, 0.525), (0.335, 0.618)],
        # Finished pizzas sit on the 3 oven shelves (plates above are raw prep).
        "pizza": [(0.480, 0.765), (0.480, 0.835), (0.480, 0.905)],
        "cola": [(0.159, 0.512), (0.184, 0.498), (0.209, 0.482)],
        "icecream": [(0.123, 0.855), (0.155, 0.855), (0.186, 0.845)],
    }

    PATCH_RADIUS = 16

    def __init__(self):
        self.counts: dict[str, int] = {k: 0 for k in self.OUTPUT_SLOTS}
        self.ready_slots: dict[str, list[tuple[float, float]]] = {k: [] for k in self.OUTPUT_SLOTS}

    @staticmethod
    def _burger_slot_metrics(hsv: np.ndarray, cx: int, cy: int, r: int) -> tuple[float, float, float, float]:
        """Return (fill_ratio, top_green, mid_green, mid_red) for a burger slot."""
        fh, fw = hsv.shape[:2]
        patch = hsv[max(0, cy - r):min(fh, cy + r), max(0, cx - r):min(fw, cx + r)]
        n = max(1, patch.shape[0] * patch.shape[1]) if patch.size else 1
        ratio = float(np.count_nonzero((patch[:, :, 1] >= 80) & (patch[:, :, 2] >= 90))) / n if patch.size else 0.0
        top = hsv[max(0, cy - 36):max(1, cy - 12), max(0, cx - 24):min(fw, cx + 24)]
        top_green = float(np.count_nonzero(
            (top[:, :, 0] >= 32) & (top[:, :, 0] <= 88) & (top[:, :, 1] >= 70) & (top[:, :, 2] >= 80)
        )) / max(1, top.shape[0] * top.shape[1]) if top.size else 0.0
        mid = hsv[max(0, cy - 16):min(fh, cy + 22), max(0, cx - 28):min(fw, cx + 28)]
        if mid.size:
            mid_area = max(1, mid.shape[0] * mid.shape[1])
            mid_green = float(np.count_nonzero(
                (mid[:, :, 0] >= 32) & (mid[:, :, 0] <= 88) & (mid[:, :, 1] >= 70) & (mid[:, :, 2] >= 80)
            )) / mid_area
            mid_red = float(np.count_nonzero(
                ((mid[:, :, 0] <= 10) | (mid[:, :, 0] >= 165)) & (mid[:, :, 1] >= 120)
            )) / mid_area
        else:
            mid_green, mid_red = 0.0, 0.0
        return ratio, top_green, mid_green, mid_red

    @staticmethod
    def _is_slot_ready(food: str, patch: np.ndarray,
                       full_hsv: np.ndarray | None = None,
                       center_px: tuple[int, int] | None = None) -> bool:
        """Per-food HSV predicate calibrated against empty vs full counter shots."""
        h = patch[:, :, 0]
        s = patch[:, :, 1]
        v = patch[:, :, 2]
        n = max(1, patch.shape[0] * patch.shape[1])

        if food == "burger":
            # Must be non-empty, closed top bun (not open-faced green), AND have lettuce filling
            # (bun+patty without lettuce/tomato has mid_red>0 from patty but mid_green~0 and cannot serve).
            if full_hsv is not None and center_px is not None:
                ratio, top_green, mid_green, _ = StockTracker._burger_slot_metrics(
                    full_hsv, center_px[0], center_px[1], StockTracker.PATCH_RADIUS
                )
                return ratio >= 0.35 and top_green <= 0.15 and mid_green >= 0.08
            ratio = float(np.count_nonzero((s >= 80) & (v >= 90))) / n
            return ratio >= 0.35
        if food == "chicken":
            # Empty plates are white/grey (S~20); cooked items are warm golden (S>=80).
            ratio = float(np.count_nonzero((s >= 80) & (v >= 90))) / n
            return ratio >= 0.35
        if food == "fries":
            # Empty boxes have blue-grey interior (H~108, S~67); fries are golden (H<=35, S>=110).
            ratio = float(np.count_nonzero((h >= 10) & (h <= 35) & (s >= 110) & (v >= 100))) / n
            return ratio >= 0.35
        if food == "pizza":
            # Baked oven pizza has warm golden color AND bright star sparkles.
            if full_hsv is not None and center_px is not None:
                cx, cy = center_px
                fh, fw = full_hsv.shape[:2]
                op = full_hsv[max(0, cy - 22):min(fh, cy + 22), max(0, cx - 40):min(fw, cx + 40)]
                warm = float(np.count_nonzero((op[:, :, 0] <= 30) & (op[:, :, 1] >= 80) & (op[:, :, 2] >= 140))) / max(1, op.shape[0] * op.shape[1])
                sparkle = int(np.count_nonzero((op[:, :, 0] >= 18) & (op[:, :, 0] <= 35) & (op[:, :, 1] >= 130) & (op[:, :, 2] >= 245)))
                return warm >= 0.25 and sparkle >= 80
            return False
        if food == "cola":
            # Full cup shows a distinct white cup rim; filling/missing cup does not.
            ratio = float(np.count_nonzero((v >= 200) & (s <= 55))) / n
            return ratio >= 0.12
        if food == "icecream":
            # Empty metal grate is saturated orange/brown; swirl top is bright pale pink/white.
            ratio = float(np.count_nonzero((v >= 200) & (s <= 125))) / n
            return ratio >= 0.30
        return False

    def update(self, frame: np.ndarray) -> dict[str, int]:
        """Recount every slot and refresh exact ready coordinates."""
        fh, fw = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        r = self.PATCH_RADIUS
        for food, slots in self.OUTPUT_SLOTS.items():
            ready_list = []
            for nx, ny in slots:
                cx, cy = int(nx * fw), int(ny * fh)
                patch = hsv[max(0, cy - r):min(fh, cy + r),
                            max(0, cx - r):min(fw, cx + r)]
                if patch.size == 0:
                    continue
                if self._is_slot_ready(food, patch, full_hsv=hsv, center_px=(cx, cy)):
                    ready_list.append((nx, ny))
            self.ready_slots[food] = ready_list
            self.counts[food] = len(ready_list)
        return dict(self.counts)

    def available(self, item: str) -> int:
        return self.counts.get(item, 0)

    def pop_slot(self, item: str, cooldowns: dict | None = None) -> tuple[float, float] | None:
        slots = self.ready_slots.get(item)
        if not slots:
            return None
        for idx, slot in enumerate(slots):
            if cooldowns and cooldowns.get((item, slot), 0) > 0:
                continue
            slots.pop(idx)
            self.counts[item] = len(slots)
            return slot
        return None


# ---------------------------------------------------------------------------
# Cooking Demand & Buffer Planner
# ---------------------------------------------------------------------------
class CookingPlanner:
    """Decide what to cook based on active orders AND maintaining counter buffer stock.

    In Undersea Restaurant, ingredients are unlimited and pre-cooking high-value
    dishes (pizza, burger) while keeping drinks/sides topped up minimizes customer
    wait times. This planner prioritizes items needed by waiting customers first,
    then tops up any counter slot that isn't already full.
    """

    COOK_TIMES: dict[str, float] = {
        "pizza": 7.0,
        "burger": 6.0,
        "chicken": 5.0,
        "fries": 4.0,
        "cola": 1.5,
        "icecream": 0.5,
    }

    TARGET_STOCK: dict[str, int] = {
        "pizza": 3,
        "burger": 4,
        "chicken": 2,
        "fries": 2,
        "cola": 3,
        "icecream": 3,
    }

    # Priority order when proactively topping up buffer stock.
    PRIORITY_ORDER = ("pizza", "burger", "chicken", "fries", "icecream", "cola")

    def __init__(self):
        self.in_progress: list[tuple[str, float]] = []

    def plan(self, orders: list[dict], stock: dict[str, int]) -> list[str]:
        """Return food items to start/assemble now, ordered by urgency."""
        now = time.monotonic()
        self.in_progress = [
            (item, ts) for item, ts in self.in_progress
            if now - ts <= self.COOK_TIMES.get(item, 6.0) * 1.5
        ]

        demand: dict[str, int] = {}
        for order in orders:
            for hit in order["items"]:
                item = hit["item"]
                demand[item] = demand.get(item, 0) + 1

        to_cook: list[str] = []
        # 1. Active demand not yet satisfied by stock or recent actions.
        for item in self.PRIORITY_ORDER:
            needed = demand.get(item, 0)
            if needed <= 0:
                continue
            avail = stock.get(item, 0)
            in_prog = sum(1 for k, _ in self.in_progress if k == item)
            cap = self.TARGET_STOCK.get(item, 2)
            deficit = min(max(0, needed - avail - in_prog), max(0, cap - avail))
            for _ in range(deficit):
                to_cook.append(item)
                self.in_progress.append((item, now))

        # 2. Proactive top-up for any empty output slot (keeps kitchen busy).
        for item in self.PRIORITY_ORDER:
            avail = stock.get(item, 0)
            in_prog = sum(1 for k, _ in self.in_progress if k == item)
            target = self.TARGET_STOCK.get(item, 2)
            if avail + in_prog < target:
                to_cook.append(item)
                self.in_progress.append((item, now))

        return to_cook


# ---------------------------------------------------------------------------
# Serving & Station Classification
# ---------------------------------------------------------------------------
def serve_item(item_name: str, target_x: float, w: int, h: int,
               source: tuple[float, float] | None = None) -> bool:
    """Drag a prepared item from its counter slot to the customer order card."""
    src = source or FOOD_OUTPUTS.get(item_name)
    if src is None:
        return False
    adb_swipe(src[0], src[1], target_x, 0.25, w, h, SWIPE_DURATION_MS)
    time.sleep(ACTION_DELAY)
    return True


def serve_order(order: dict, w: int, h: int, stock: StockTracker,
                cooldowns: dict | None = None,
                dragged_log: list[tuple[str, tuple[float, float]]] | None = None) -> int:
    """Serve all ready items in a single customer order in one batched ADB call."""
    card_x = order["x"] / w
    swipes: list[tuple[float, float, float, float]] = []
    items_planned: list[tuple[str, tuple[float, float]]] = []
    for hit in sorted(order["items"], key=lambda i: i["score"], reverse=True):
        item = hit["item"]
        slot = stock.pop_slot(item, cooldowns=cooldowns)
        if slot is not None:
            swipes.append((slot[0], slot[1], card_x, 0.25))
            items_planned.append((item, slot))
    if not swipes:
        return 0
    adb_swipes(swipes, w, h, SWIPE_DURATION_MS)
    if ACTION_DELAY > 0:
        time.sleep(ACTION_DELAY)
    for item, slot in items_planned:
        if dragged_log is not None:
            dragged_log.append((item, slot))
        print(f"[serve] dragged {item} to card x={card_x:.3f}")
    return len(swipes)


def load_station_model() -> dict | None:
    """Load labeled station examples; absent or corrupt models fail closed."""
    try:
        data = np.load(STATION_MODEL_PATH, allow_pickle=False)
        return {
            "features": data["features"].astype(np.float32),
            "labels": data["labels"].astype(np.int8),
            "families": data["families"],
        }
    except (OSError, KeyError, ValueError):
        return None


def classify_station(frame: np.ndarray, center: tuple[float, float],
                     model: dict | None, family: str = "grill") -> tuple[str | None, float]:
    """Classify a station cell ('empty' or 'occupied') using nearest labeled example."""
    if model is None:
        return None, 0.0
    patch = crop_patch(frame, center)
    sample = station_features(patch)
    mask = model["families"] == family
    features = model["features"][mask]
    labels = model["labels"][mask]
    if not len(features):
        return None, 0.0
    distances = np.linalg.norm(features - sample, axis=1)
    empty_distance = float(np.min(distances[labels == 0])) if np.any(labels == 0) else float("inf")
    occupied_distance = float(np.min(distances[labels == 1])) if np.any(labels == 1) else float("inf")
    gap = abs(empty_distance - occupied_distance)
    best = min(empty_distance, occupied_distance)
    if best > 0.65 or gap < 0.12:
        return None, best
    return ("empty" if empty_distance < occupied_distance else "occupied"), best


def classify_grill(frame: np.ndarray, center: tuple[float, float], model: dict | None) -> tuple[str | None, float]:
    """Backwards-compatible wrapper for grill classification."""
    return classify_station(frame, center, model, family="grill")


class StationStateDetector:
    """HSV fallback detector for fryer and oven states when model is absent/uncertain."""

    @staticmethod
    def check_fryer(frame: np.ndarray, center: tuple[float, float]) -> str | None:
        """Detect whether a fryer basket is actively frying, holding cooked food, or empty oil."""
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        cx, cy = int(center[0] * w), int((center[1] + 0.065) * h)
        # Green circular timer appears at the bottom of an active basket.
        timer_patch = hsv[max(0, cy - 18):min(h, cy + 18), max(0, cx - 18):min(w, cx + 18)]
        if timer_patch.size:
            green = cv2.inRange(timer_patch, np.array([35, 80, 80]), np.array([90, 255, 255]))
            if np.count_nonzero(green) > timer_patch.shape[0] * timer_patch.shape[1] * 0.12:
                return "occupied"
        # Distinguish cooked golden-brown food in the basket from bare yellow oil.
        bx, by = int(center[0] * w), int(center[1] * h)
        basket = hsv[max(0, by - 28):min(h, by + 28), max(0, bx - 28):min(w, bx + 28)]
        if basket.size == 0:
            return None
        area = max(1, basket.shape[0] * basket.shape[1])
        brown = float(np.count_nonzero(
            (basket[:, :, 0] <= 17) & (basket[:, :, 1] >= 100)
            & (basket[:, :, 2] >= 70) & (basket[:, :, 2] <= 210)
        )) / area
        if brown >= 0.05:
            return "occupied"
        bright_yel = float(np.count_nonzero(
            (basket[:, :, 0] >= 18) & (basket[:, :, 0] <= 32)
            & (basket[:, :, 1] >= 160) & (basket[:, :, 2] >= 200)
        )) / area
        if bright_yel >= 0.65 and brown <= 0.02:
            return "empty"
        return None

    @staticmethod
    def check_oven(frame: np.ndarray, center: tuple[float, float]) -> str | None:
        """Detect whether an oven shelf holds a pizza vs an empty white plate."""
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        cx, cy = int(center[0] * w), int(center[1] * h)
        patch = hsv[max(0, cy - 22):min(h, cy + 22), max(0, cx - 30):min(w, cx + 30)]
        if patch.size == 0:
            return None
        warm = float(np.count_nonzero(
            (patch[:, :, 0] <= 30) & (patch[:, :, 1] >= 80) & (patch[:, :, 2] >= 140)
        )) / max(1, patch.shape[0] * patch.shape[1])
        if warm >= 0.25:
            return "occupied"
        if warm <= 0.05:
            return "empty"
        return None


def _pizza_plate_is_topped(frame: np.ndarray, center: tuple[float, float]) -> bool:
    """Return True if a pizza prep plate already has red sauce/sausage toppings."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    cx, cy = int(center[0] * w), int(center[1] * h)
    patch = hsv[max(0, cy - 20):min(h, cy + 20), max(0, cx - 25):min(w, cx + 25)]
    if patch.size == 0:
        return False
    red = float(np.count_nonzero(
        ((patch[:, :, 0] <= 12) | (patch[:, :, 0] >= 165)) & (patch[:, :, 1] >= 80)
    )) / max(1, patch.shape[0] * patch.shape[1])
    return red >= 0.15


def _grill_has_patty(frame: np.ndarray, center: tuple[float, float]) -> str | None:
    """HSV fallback for grill cells: distinguish meat patty vs bare grate."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    cx, cy = int(center[0] * w), int(center[1] * h)
    patch = hsv[max(0, cy - 22):min(h, cy + 22), max(0, cx - 32):min(w, cx + 32)]
    if patch.size == 0:
        return None
    meat = float(np.count_nonzero(
        (patch[:, :, 0] <= 20) & (patch[:, :, 1] >= 80) & (patch[:, :, 2] >= 70)
    )) / max(1, patch.shape[0] * patch.shape[1])
    if meat >= 0.45:
        return "occupied"
    if meat <= 0.25:
        return "empty"
    return None


def _grill_is_cooked(frame: np.ndarray, center: tuple[float, float]) -> bool:
    """Return True if an occupied grill cell has no active green cooking timer."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    cx, cy = int((center[0] + 0.015) * w), int((center[1] - 0.025) * h)
    patch = hsv[max(0, cy - 16):min(h, cy + 16), max(0, cx - 16):min(w, cx + 16)]
    if patch.size == 0:
        return True
    green = cv2.inRange(patch, np.array([35, 80, 80]), np.array([90, 255, 255]))
    return np.count_nonzero(green) < patch.shape[0] * patch.shape[1] * 0.10


def keep_stations_cooking(frame: np.ndarray, w: int, h: int, model: dict | None,
                          planner: CookingPlanner | None = None,
                          orders: list[dict] | None = None,
                          stock: StockTracker | None = None,
                          dry_run: bool = False) -> None:
    """Collect finished food, load empty stations, and prep needed dishes."""
    if planner is None or orders is None or stock is None:
        non_grill_points = [p for p in COOKING_POINTS if p not in GRILL_POINTS]
        if not dry_run:
            adb_taps(non_grill_points, w, h, TAP_INTERVAL_MS)
        empty_grills = []
        for point in GRILL_POINTS:
            state, _ = classify_grill(frame, point, model)
            if state == "empty":
                empty_grills.extend((STATION_TAPS["raw_patty"], point))
            elif state == "occupied" and _grill_is_cooked(frame, point):
                empty_grills.append(point)
        if empty_grills and not dry_run:
            adb_taps(empty_grills, w, h, TAP_INTERVAL_MS)
        return

    stock_counts = stock.counts
    to_cook = planner.plan(orders, stock_counts)
    taps: list[tuple[float, float]] = []

    # 1. Collect finished fryer items & refill empty baskets.
    fryer_specs = (
        ("chicken", FRYER_POINTS[0], STATION_TAPS["fryer_chicken"], STATION_TAPS["raw_chicken"], 2),
        ("fries", FRYER_POINTS[1], STATION_TAPS["fryer_fries"], STATION_TAPS["raw_fries"], 2),
    )
    for food, center, basket_tap, raw_tap, max_slots in fryer_specs:
        f_state, _ = classify_station(frame, center, model, family="fryer")
        if f_state is None:
            f_state = StationStateDetector.check_fryer(frame, center)
        collected = f_state != "empty" and stock_counts.get(food, 0) < max_slots
        if collected:
            taps.append(basket_tap)
        # Refill empty baskets immediately, and also right after collecting a finished basket.
        if f_state != "occupied" or collected:
            taps.append(raw_tap)

    # 2. Keep all unlocked oven shelves baking AND both prep plates pre-topped.
    oven_occupied = 0
    for center in OVEN_POINTS:
        o_state, _ = classify_station(frame, center, model, family="oven")
        if o_state is None:
            o_state = StationStateDetector.check_oven(frame, center)
        if o_state == "occupied":
            oven_occupied += 1

    prep_plates = (
        ((0.497, 0.515), STATION_TAPS["pizza_plate_1"]),
        ((0.497, 0.630), STATION_TAPS["pizza_plate_2"]),
    )
    free_oven = max(0, len(OVEN_POINTS) - oven_occupied)
    for plate_center, plate_tap in prep_plates:
        if not _pizza_plate_is_topped(frame, plate_center):
            taps.extend((STATION_TAPS["pizza_onion"], STATION_TAPS["pizza_sausage"]))
            if free_oven > 0:
                taps.append(plate_tap)
                free_oven -= 1
        elif free_oven > 0:
            # Already pre-topped; send directly into an open oven shelf.
            taps.append(plate_tap)
            free_oven -= 1

    # 3. Burger grills & assembly: keep all 4 grills cooking and finish all 4 burgers.
    burger_count = stock_counts.get("burger", 0)
    missing_burgers = max(0, 4 - burger_count)
    # Count slots that already hold bun + patty without lettuce/tomato toppings.
    hsv_full = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    fh, fw = frame.shape[:2]
    patty_only_slots = 0
    for nx, ny in StockTracker.OUTPUT_SLOTS["burger"]:
        ratio, top_g, mid_g, mid_r = StockTracker._burger_slot_metrics(
            hsv_full, int(nx * fw), int(ny * fh), StockTracker.PATCH_RADIUS
        )
        if ratio >= 0.35 and top_g <= 0.15 and mid_g < 0.08 and mid_r >= 0.06:
            patty_only_slots += 1

    cooked_grills = []
    empty_grills = []
    uncertain_grills = 0
    for point in GRILL_POINTS:
        state, _ = classify_grill(frame, point, model)
        if state is None:
            state = _grill_has_patty(frame, point)
        if state == "empty":
            empty_grills.append(point)
        elif state == "occupied" and _grill_is_cooked(frame, point):
            cooked_grills.append(point)
        elif state is None:
            uncertain_grills += 1

    used_grills: list[tuple[float, float]] = []
    if missing_burgers > 0:
        # Finish any bun+patty plates waiting for lettuce/tomato first.
        fix_toppings = min(missing_burgers, patty_only_slots)
        for _ in range(fix_toppings):
            taps.extend((STATION_TAPS["lettuce"], STATION_TAPS["tomato"]))
        new_burgers_needed = missing_burgers - fix_toppings
        if new_burgers_needed > 0 and cooked_grills:
            used_grills = cooked_grills[:new_burgers_needed]
            # Order: bun -> lettuce -> tomato -> cooked_patty avoids Missing ingredients popups.
            taps.extend([STATION_TAPS["bun"]] * len(used_grills))
            for _ in range(len(used_grills)):
                taps.extend((STATION_TAPS["lettuce"], STATION_TAPS["tomato"]))
            taps.extend(used_grills)
        elif new_burgers_needed > 0:
            # Keep buns ready on empty slots while patties cook.
            taps.extend([STATION_TAPS["bun"]] * new_burgers_needed)

    # 4. Drinks & Ice Cream (top up whenever slots have room).
    if stock_counts.get("cola", 0) < 3:
        taps.append(STATION_TAPS["cola"])

    if stock_counts.get("icecream", 0) < 3:
        ready_ic = set(stock.ready_slots.get("icecream", []))
        ic_pairs = (
            (StockTracker.OUTPUT_SLOTS["icecream"][0], STATION_TAPS["icecream_1"]),
            (StockTracker.OUTPUT_SLOTS["icecream"][1], STATION_TAPS["icecream_2"]),
            (StockTracker.OUTPUT_SLOTS["icecream"][2], STATION_TAPS["icecream_3"]),
        )
        for out_slot, lever_tap in ic_pairs:
            if out_slot not in ready_ic:
                taps.append(lever_tap)

    # Pre-load currently empty/uncertain grills at the start of the batch,
    # and refill newly cleared `used_grills` at the end after assembly clears them.
    pre_refill = min(4, len(empty_grills) + uncertain_grills)
    post_refill = min(4 - pre_refill, len(used_grills))
    if pre_refill > 0 or post_refill > 0:
        taps = ([STATION_TAPS["raw_patty"]] * pre_refill) + taps + ([STATION_TAPS["raw_patty"]] * post_refill)

    if taps and not dry_run:
        adb_taps(taps, w, h, TAP_INTERVAL_MS)


def fill_starter_stock(w: int, h: int) -> None:
    """Apply the initial ingredient and drink stock taps once at round start."""
    points = [point for point, count in STARTER_STOCK_TAPS for _ in range(count)]
    adb_taps(points, w, h, TAP_INTERVAL_MS)


def landscape_frame(frame: np.ndarray) -> np.ndarray:
    """Rotate portrait device captures counter-clockwise to the game's landscape layout."""
    h, w = frame.shape[:2]
    if h > w:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def round_timer_visible(frame: np.ndarray) -> bool:
    """Fast OpenCV check for whether the top-center green timer bar is present."""
    h, w = frame.shape[:2]
    roi = frame[int(0.02 * h):int(0.06 * h), int(0.45 * w):int(0.55 * w)]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([38, 90, 90]), np.array([85, 255, 255]))
    return int(np.count_nonzero(green)) > roi.shape[0] * roi.shape[1] * 0.25


def read_round_seconds(frame: np.ndarray) -> int | None:
    """Read the numeric round countdown inside the top-center green bar."""
    h, w = frame.shape[:2]
    roi = frame[int(0.02 * h):int(0.06 * h), int(0.46 * w):int(0.54 * w)]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Tight pure-white mask prevents the shrinking bar's yellow background from bleeding in.
    mask = cv2.inRange(hsv, np.array([0, 0, 205]), np.array([180, 55, 255]))
    inv = cv2.bitwise_not(mask)
    inv = cv2.copyMakeBorder(inv, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    inv = cv2.resize(inv, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    try:
        text = pytesseract.image_to_string(
            inv,
            config="--psm 7 -c tessedit_char_whitelist=0123456789",
            timeout=1.0,
        )
    except RuntimeError:
        return None
    numbers = re.findall(r"\d+", text)
    if not numbers:
        return None
    seconds = int(numbers[0])
    return seconds if 0 <= seconds <= 300 else None


def read_score(frame: np.ndarray) -> int | None:
    """Read the earned coins/score from the cash box on the right counter."""
    h, w = frame.shape[:2]
    roi = frame[int(0.402 * h):int(0.442 * h), int(0.858 * w):int(0.896 * w)]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 165]), np.array([180, 180, 255]))
    inv = cv2.bitwise_not(mask)
    inv = cv2.copyMakeBorder(inv, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    inv = cv2.resize(inv, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    try:
        text = pytesseract.image_to_string(
            inv,
            config="--psm 7 -c tessedit_char_whitelist=0123456789",
            timeout=1.0,
        )
    except RuntimeError:
        return None
    numbers = re.findall(r"\d+", text)
    if numbers:
        return int(numbers[0])
    return None


def adb_home() -> None:
    """Minimize the game after the configured safety cutoff."""
    subprocess.run([ADB_EXE, "shell", "input", "keyevent", "KEYCODE_HOME"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def main() -> None:
    global MATCH_THRESHOLD
    parser = argparse.ArgumentParser(description="Live ADB auto-cook and serve helper for MOBA Restaurant")
    parser.add_argument("--dry-run", action="store_true", help="read screenshots and log detections without tapping")
    parser.add_argument("--autocook-only", action="store_true", help="disable serving; only repeat cooking taps")
    parser.add_argument("--threshold", type=float, default=MATCH_THRESHOLD, help="base template confidence (0..1)")
    parser.add_argument("--stop-at", type=int, default=30,
                        help="minimize with this many seconds remaining (0 disables cutoff; default: 30)")
    parser.add_argument("--capture-every", type=float, default=10.0,
                        help="save an active-round frame every N seconds for later labeling (0 disables)")
    parser.add_argument("--smart-cook", action="store_true", default=True,
                        help="use demand-aware + buffer cooking (default: on)")
    parser.add_argument("--no-smart-cook", action="store_false", dest="smart_cook",
                        help="disable smart cooking; tap all stations every cycle")
    parser.add_argument("--serve-all", action="store_true", default=True,
                        help="serve all ready items in the highest-priority order (default: on)")
    parser.add_argument("--no-serve-all", action="store_false", dest="serve_all",
                        help="serve only one item per cycle (original behavior)")
    parser.add_argument("--start", action="store_true",
                        help="tap the Start button automatically if currently on the event lobby screen")
    parser.add_argument("--plan-a", action="store_true",
                        help="start round, cook continuously without serving or 30s cutoff (--start --autocook-only --stop-at 0)")
    parser.add_argument("--ocr-payout", action="store_true",
                        help="OCR order card payouts each frame (slower; disabled by default)")
    args = parser.parse_args()
    if args.plan_a:
        args.start = True
        args.autocook_only = True
        args.stop_at = 0
    if not 0.0 < args.threshold <= 1.0:
        parser.error("--threshold must be greater than 0 and at most 1")
    MATCH_THRESHOLD = args.threshold
    templates = load_templates(ORDER_TEMPLATES_DIR, trim_borders=True)
    if not templates:
        templates = load_templates(TEMPLATES_DIR, trim_borders=False)
    print(f"[+] Loaded order templates: {list(templates)}")
    station_model = load_station_model()
    if station_model is None:
        print("[!] Station model unavailable; grill slots will be left untouched.")
    else:
        print(f"[+] Loaded station examples: {len(station_model['labels'])}")

    stock_tracker = StockTracker()
    cooking_planner = CookingPlanner() if args.smart_cook else None

    print(f"[+] Starting live loop: {len(COOKING_POINTS)} cooking points, {TAP_INTERVAL_MS} ms spacing; "
          f"serving {'off' if args.autocook_only else 'on'}; "
          f"smart-cook {'on' if args.smart_cook else 'off'}; "
          f"serve-all {'on' if args.serve_all else 'off'}.")
    if args.dry_run:
        print("[+] Dry run enabled: no game taps will be sent.")
    elif args.start:
        probe = landscape_frame(adb_screencap())
        if read_round_seconds(probe) is None:
            ph, pw = probe.shape[:2]
            print("[+] Tapping Start on event lobby screen...")
            adb_tap(0.875, 0.900, pw, ph)
            time.sleep(1.0)

    inactive_since = None
    round_started = False
    safety_deadline = None
    last_seconds_left = None
    last_ocr_sync = 0.0
    wait_started = time.monotonic()
    starter_stock_filled = False
    last_capture = 0.0
    last_score = None
    orders_served = 0
    capture_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_captures")
    while True:
        try:
            now = time.monotonic()
            if safety_deadline is not None and now >= safety_deadline:
                print(f"[+] Wall-clock safety cutoff reached ({args.stop_at}s); minimizing the game.")
                if last_score is not None:
                    print(f"[+] Final score: {last_score}")
                if not args.dry_run:
                    adb_home()
                break

            frame = landscape_frame(adb_screencap())
            h, w = frame.shape[:2]
            now = time.monotonic()
            bar_visible = round_timer_visible(frame)
            need_ocr = (
                not round_started
                or not bar_visible
                or (now - last_ocr_sync >= 3.5)
                or (safety_deadline is not None and safety_deadline - now <= 8.0 and now - last_ocr_sync >= 0.8)
            )
            seconds_left = read_round_seconds(frame) if need_ocr else None
            if seconds_left is not None and last_seconds_left is not None:
                expected = last_seconds_left - (now - last_ocr_sync)
                # Reject impossible OCR drops/spikes (e.g. 91s -> 2s glitch) when bar is visible.
                if bar_visible and not (expected - 8.0 <= seconds_left <= expected + 3.0):
                    seconds_left = None
            if seconds_left is not None:
                last_ocr_sync = now
                inactive_since = None
                round_started = True
                last_seconds_left = seconds_left
                if args.stop_at > 0:
                    candidate_deadline = now + max(0.0, seconds_left - args.stop_at)
                    safety_deadline = candidate_deadline if safety_deadline is None else min(safety_deadline, candidate_deadline)

                print(f"[timer] {seconds_left}s remaining | served: {orders_served}")
                if args.stop_at > 0 and seconds_left <= args.stop_at:
                    last_score = read_score(frame)
                    print(f"[+] Safety cutoff reached ({args.stop_at}s); minimizing the game.")
                    if last_score is not None:
                        print(f"[+] Final score: {last_score}")
                    if not args.dry_run:
                        adb_home()
                    break
                if not starter_stock_filled and not args.dry_run:
                    print("[stock] filling requested starter stock")
                    fill_starter_stock(w, h)
                    starter_stock_filled = True
            elif round_started and bar_visible:
                inactive_since = None
                est_left = int(max(0.0, (safety_deadline - now) + args.stop_at)) if safety_deadline is not None else max(0, (last_seconds_left or 0) - int(now - last_ocr_sync))
                print(f"[timer] ~{est_left}s remaining | served: {orders_served}")
            elif not round_started:
                if now - wait_started >= 20.0:
                    print("[+] Round timer did not appear; stopping.")
                    break
                time.sleep(0.15)
                continue
            elif inactive_since is None:
                inactive_since = now
                time.sleep(0.15)
                continue
            elif now - inactive_since >= 2.0:
                print("[+] Round timer is gone; stopping the action loop.")
                if args.stop_at > 0 and last_seconds_left is not None and last_seconds_left <= args.stop_at + 10 and not args.dry_run:
                    print("[+] Near cutoff; minimizing game to protect ticket.")
                    adb_home()
                if last_score is not None:
                    print(f"[+] Final score: {last_score}")
                break
            else:
                time.sleep(0.15)
                continue

            if args.capture_every > 0 and now - last_capture >= args.capture_every:
                os.makedirs(capture_dir, exist_ok=True)
                tag = seconds_left if seconds_left is not None else int(max(0.0, (safety_deadline - now) + args.stop_at)) if safety_deadline else 0
                name = f"round_{int(time.time())}_{tag}s.png"
                threading.Thread(
                    target=cv2.imwrite,
                    args=(os.path.join(capture_dir, name), frame.copy()),
                    daemon=True,
                ).start()
                last_capture = now

            stock_counts = stock_tracker.update(frame)
            stock_summary = ", ".join(f"{k}={v}" for k, v in stock_counts.items() if v > 0)
            if stock_summary:
                print(f"[stock] ready: {stock_summary}")

            orders = []
            if not args.autocook_only:
                orders = detect_order_items(frame, templates, read_payout=args.ocr_payout)
                for order in orders:
                    rush_tag = " RUSH" if order["is_rush"] else ""
                    payout_str = f" reward={order['payout']}" if order["payout"] is not None else ""
                    print(f"[order x={order['x'] / w:.3f} timer={order['timer_fill']:.2f}{rush_tag}{payout_str}] " + ", ".join(
                        f"{hit['item']} ({hit['score']:.2f})" for hit in order["items"]))
                if orders and not args.dry_run:
                    priority_orders = sorted(
                        orders,
                        key=lambda o: (
                            o["timer_fill"],
                            0 if o["is_rush"] else 1,
                            -(o["payout"] if o["payout"] is not None else 0),
                        ),
                    )
                    if args.serve_all:
                        all_swipes: list[tuple[float, float, float, float]] = []
                        all_planned: list[tuple[str, tuple[float, float], float]] = []
                        for priority in priority_orders:
                            if not priority["items"]:
                                continue
                            card_x = priority["x"] / w
                            for hit in sorted(priority["items"], key=lambda i: i["score"], reverse=True):
                                item = hit["item"]
                                slot = stock_tracker.pop_slot(item)
                                if slot is not None:
                                    all_swipes.append((slot[0], slot[1], card_x, 0.25))
                                    all_planned.append((item, slot, card_x))
                        if all_swipes:
                            adb_swipes(all_swipes, w, h, SWIPE_DURATION_MS)
                            if ACTION_DELAY > 0:
                                time.sleep(ACTION_DELAY)
                            for item, slot, card_x in all_planned:
                                print(f"[serve] dragged {item} to card x={card_x:.3f}")
                            orders_served += len(all_swipes)
                    else:
                        priority = priority_orders[0]
                        if priority["items"]:
                            item = max(priority["items"], key=lambda hit: hit["score"])
                            slot = stock_tracker.pop_slot(item["item"])
                            if slot is not None and serve_item(item["item"], priority["x"] / w, w, h, source=slot):
                                print(f"[serve] dragged {item['item']} to card x={priority['x'] / w:.3f}")
                                orders_served += 1

            if not args.dry_run:
                if safety_deadline is not None and time.monotonic() >= safety_deadline:
                    continue
                keep_stations_cooking(
                    frame, w, h, station_model,
                    planner=cooking_planner,
                    orders=orders,
                    stock=stock_tracker,
                    dry_run=args.dry_run,
                )

        except KeyboardInterrupt:
            print("\n[+] Stopped by user.")
            if last_score is not None:
                print(f"[+] Final score: {last_score}")
            break
        except Exception as exc:
            print(f"[!] Error: {exc}")
            time.sleep(1.0)


if __name__ == "__main__":
    main()
