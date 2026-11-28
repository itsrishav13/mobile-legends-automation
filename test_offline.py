"""Offline validation across saved gameplay screenshots and lobby frame."""
import os
import sys
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_station_model import FRYERS, GRILLS, OVENS
from auto_undersea_restaurant import (
    CookingPlanner,
    ORDER_TEMPLATES_DIR,
    StockTracker,
    StationStateDetector,
    TEMPLATES_DIR,
    classify_station,
    detect_order_items,
    load_station_model,
    load_templates,
    read_round_seconds,
    read_score,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
TEST_IMAGES = [
    "2Screenshot_20261127_221144_com.mobiin.gp.jpg",
    "Screenshot_20261127_221450_com.mobiin.gp.jpg",
    "Screenshot_20261127_221458_com.mobiin.gp.jpg",
    "rotated_mechanics.jpg",
    "live_check.png",
]


def main() -> None:
    templates = load_templates(ORDER_TEMPLATES_DIR, trim_borders=True)
    if not templates:
        templates = load_templates(TEMPLATES_DIR, trim_borders=False)
    print(f"Templates loaded: {list(templates)}")

    model = load_station_model()
    assert model is not None, "station_model.npz failed to load"
    print(f"Station model: {len(model['labels'])} examples, families: {sorted(set(model['families']))}")

    tracker = StockTracker()
    planner = CookingPlanner()

    for img_name in TEST_IMAGES:
        path = os.path.join(ROOT, img_name)
        if not os.path.exists(path):
            continue
        frame = cv2.imread(path)
        assert frame is not None, f"Failed to decode {img_name}"
        if frame.shape[0] > frame.shape[1]:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        h, w = frame.shape[:2]

        seconds = read_round_seconds(frame)
        score = read_score(frame)
        print(f"\n=== {img_name} ({w}x{h}) ===")
        print(f"  Timer: {seconds}s | Score: {score}")

        if img_name == "live_check.png":
            assert seconds is None, f"Lobby frame falsely triggered active timer: {seconds}"
            continue

        assert seconds is not None, f"Failed to read timer on {img_name}"
        orders = detect_order_items(frame, templates, read_payout=True)
        for o in orders:
            items_str = ", ".join(f"{hit['item']}({hit['score']:.2f})" for hit in o["items"])
            print(f"  Order x={o['x']/w:.3f} fill={o['timer_fill']:.2f} rush={o['is_rush']} payout={o['payout']}: [{items_str}]")

        stock = tracker.update(frame)
        print(f"  Stock: {stock}")
        plan = planner.plan(orders, stock)
        print(f"  Plan: {plan}")

        grills = [classify_station(frame, pt, model, "grill")[0] for pt in GRILLS]
        fryers = [classify_station(frame, pt, model, "fryer")[0] or StationStateDetector.check_fryer(frame, pt) for pt in FRYERS]
        ovens = [classify_station(frame, pt, model, "oven")[0] or StationStateDetector.check_oven(frame, pt) for pt in OVENS]
        print(f"  Grills={grills} Fryers={fryers} Ovens={ovens}")

    print("\nALL OFFLINE CHECKS PASSED")


if __name__ == "__main__":
    main()
