"""Step 4: measure the detector and the OCR separately.

    python 4_evaluate.py                           detector + OCR
    python 4_evaluate.py --only ocr
    python 4_evaluate.py --model models/baseline.pt
"""

import argparse
import csv
from pathlib import Path

import cv2

from plate_reader import (DATASET, ENGINES, METHODS, ROOT, clean_text,
                          crop_plate, default_model, load_true_boxes, read_plate)


def edit_distance(a, b):
    """How many letters must be added, removed or changed to turn a into b."""
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        new = [i]
        for j, cb in enumerate(b, 1):
            new.append(min(row[j] + 1, new[j - 1] + 1, row[j - 1] + (ca != cb)))
        row = new
    return row[-1]


def evaluate_detector(model_path):
    from ultralytics import YOLO
    m = YOLO(str(model_path)).val(data=str(DATASET / "data.yaml"), split="test",
                                  project=str(ROOT / "runs"), name="test",
                                  verbose=False).box
    print(f"\nDETECTOR ({model_path})")
    print(f"Precision {m.mp:.3f} | Recall {m.mr:.3f} | "
          f"mAP50 {m.map50:.3f} | mAP50-95 {m.map:.3f}")


def evaluate_ocr():
    csv_path = ROOT / "ground_truth.csv"
    if not csv_path.exists():
        raise SystemExit("Run 3_label_plates.py first.")
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if clean_text(r["text"] or "")]
    rows = [r for r in rows if r["text"].strip().upper() != "UNREADABLE"]
    if not rows:
        raise SystemExit("ground_truth.csv has no plate text yet. Fill it in first.")

    plates = []
    for r in rows:
        path = DATASET / "test" / "images" / r["image"]
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        boxes = load_true_boxes(DATASET / "test" / "labels" / f"{path.stem}.txt",
                                width, height)
        plates.append((r, crop_plate(image, boxes[int(r["plate_no"])])))

    print(f"\nOCR on {len(plates)} labelled plates (cropped with the true boxes)")
    print(f"{'engine':10s} {'method':9s} {'fully correct':>14s} {'char accuracy':>14s}")
    details = []
    for engine in ENGINES:
        for method in METHODS + ["best"]:
            correct = errors = letters = 0
            for r, crop in plates:
                truth = clean_text(r["text"])
                guess, _ = read_plate(crop, engine, method)
                wrong = min(edit_distance(guess, truth), len(truth))
                correct += guess == truth
                errors += wrong
                letters += len(truth)
                details.append([r["image"], r["plate_no"], engine, method,
                                truth, guess, guess == truth])
            print(f"{engine:10s} {method:9s} {correct:>7d}/{len(plates):<6d} "
                  f"{1 - errors / letters:>13.1%}")

    out = ROOT / "ocr_results.csv"
    with open(out, "w", newline="") as f:
        csv.writer(f).writerows([["image", "plate_no", "engine", "method",
                                  "truth", "guess", "correct"], *details])
    print("Every single read is saved in", out.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=default_model())
    parser.add_argument("--only", choices=["detector", "ocr"])
    args = parser.parse_args()
    if args.only != "ocr":
        evaluate_detector(args.model)
    if args.only != "detector":
        evaluate_ocr()
