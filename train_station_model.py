"""Train a small OpenCV nearest-neighbour station-state model from saved runs.

The examples are deliberately labeled by station family and state. Unknown or
low-confidence patches are rejected by the runtime rather than acted on.

Supported station families:
  - grill:  4 cells (empty and occupied examples across all 4 grates)
  - fryer:  2 baskets (chicken and fries; empty and occupied examples)
  - oven:   3 pizza oven shelves (empty and occupied examples)
"""
from __future__ import annotations

import os
import cv2
import numpy as np


ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "station_model.npz")

RUNS = {
    "run_empty": (
        "2Screenshot_20261127_221144_com.mobiin.gp.jpg",
        {
            "grill": (0, 0, 0, 0),
            "fryer": (0, 0),
            "oven": (0, 0, 0),
        },
    ),
    "run_a": (
        "Screenshot_20261127_221450_com.mobiin.gp.jpg",
        {
            "grill": (1, 1, 0, 0),
            "fryer": (1, 1),
            "oven": (1, 1, 0),
        },
    ),
    "run_b": (
        "Screenshot_20261127_221458_com.mobiin.gp.jpg",
        {
            "grill": (1, 1, 0, 0),
            "fryer": (1, 1),
            "oven": (1, 1, 0),
        },
    ),
    "run_live": (
        os.path.join("training_captures", "round_1795845026_115s.png"),
        {
            "grill": (1, 1, 1, 1),
            "fryer": (1, 1),
            "oven": (1, 1, 1),
        },
    ),
}

# Four fixed grill-cell centers in normalized landscape coordinates.
GRILLS = (
    (0.765, 0.562),
    (0.840, 0.562),
    (0.765, 0.650),
    (0.840, 0.650),
)

# Fryer baskets: left = chicken, right = fries.
FRYERS = (
    (0.255, 0.765),
    (0.315, 0.765),
)

# Pizza oven shelves (top, middle, bottom).
OVENS = (
    (0.480, 0.765),
    (0.480, 0.835),
    (0.480, 0.905),
)

FAMILY_CENTERS: dict[str, tuple[tuple[float, float], ...]] = {
    "grill": GRILLS,
    "fryer": FRYERS,
    "oven": OVENS,
}

PATCH_SIZE = (144, 88)


def crop_patch(frame: np.ndarray, center: tuple[float, float]) -> np.ndarray:
    h, w = frame.shape[:2]
    cx, cy = int(center[0] * w), int(center[1] * h)
    pw, ph = PATCH_SIZE
    x0, y0 = max(0, cx - pw // 2), max(0, cy - ph // 2)
    x1, y1 = min(w, cx + pw // 2), min(h, cy + ph // 2)
    return frame[y0:y1, x0:x1]


def features(patch: np.ndarray) -> np.ndarray:
    patch = cv2.resize(patch, (96, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, None).reshape(-1).astype(np.float32)
    shape = cv2.resize(gray, (24, 16), interpolation=cv2.INTER_AREA).reshape(-1).astype(np.float32) / 255.0
    combined = np.concatenate((shape, hist * 2.0))
    return combined / max(float(np.linalg.norm(combined)), 1e-6)


def main() -> None:
    rows, labels, families, sources = [], [], [], []
    for run, (filename, run_labels) in RUNS.items():
        path = os.path.join(ROOT, filename)
        if not os.path.exists(path):
            continue
        frame = cv2.imread(path)
        if frame is None:
            raise FileNotFoundError(path)
        if frame.shape[0] > frame.shape[1]:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        for family_name, centers in FAMILY_CENTERS.items():
            family_labels = run_labels[family_name]
            for index, (center, label) in enumerate(zip(centers, family_labels)):
                patch = crop_patch(frame, center)
                rows.append(features(patch))
                labels.append(label)
                families.append(family_name)
                sources.append(f"{run}:{family_name}_{index + 1}")

    np.savez_compressed(
        MODEL_PATH,
        features=np.asarray(rows, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int8),
        families=np.asarray(families),
        sources=np.asarray(sources),
    )
    print(f"Saved {len(rows)} labeled patches to {os.path.basename(MODEL_PATH)}")
    print(f"  empty: {labels.count(0)}, occupied: {labels.count(1)}")
    for family_name in FAMILY_CENTERS:
        count = families.count(family_name)
        if count:
            print(f"  {family_name}: {count} examples")

    x = np.asarray(rows, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int8)
    fam = np.asarray(families)
    src = np.asarray(sources)
    checks = []
    for held_out in RUNS:
        validation = np.char.startswith(src, held_out + ":")
        training = ~validation
        if not np.any(validation) or not np.any(training):
            continue
        for sample, expected, sample_fam in zip(x[validation], y[validation], fam[validation]):
            family_mask = training & (fam == sample_fam)
            if not np.any(family_mask):
                continue
            distances = np.linalg.norm(x[family_mask] - sample, axis=1)
            predicted = int(y[family_mask][int(np.argmin(distances))])
            checks.append(predicted == int(expected))
    if checks:
        print(f"  leave-one-screenshot-out: {sum(checks)}/{len(checks)} station states matched")


if __name__ == "__main__":
    main()
