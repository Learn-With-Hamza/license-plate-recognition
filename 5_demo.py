"""Step 5: run the full system on an image or a folder.

    python 5_demo.py car.jpg
    python 5_demo.py dataset/test/images
"""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from plate_reader import ENGINES, ROOT, crop_plate, default_model, read_plate

parser = argparse.ArgumentParser()
parser.add_argument("input", type=Path)
parser.add_argument("--model", type=Path, default=default_model())
parser.add_argument("--engine", choices=ENGINES, default="easyocr")
parser.add_argument("--conf", type=float, default=0.35)
args = parser.parse_args()

if args.input.is_dir():
    paths = sorted(p for p in args.input.iterdir()
                   if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
else:
    paths = [args.input]

out = ROOT / "results"
out.mkdir(exist_ok=True)
print("Model:", args.model)
model = YOLO(str(args.model))

for path in paths:
    image = cv2.imread(str(path))
    if image is None:
        print(path.name, "-> could not open")
        continue
    result = model.predict(image, conf=args.conf, imgsz=640, verbose=False)[0]
    drawn = image.copy()
    texts = []
    for box in result.boxes.xyxy.tolist():
        text, confidence = read_plate(crop_plate(image, box), args.engine)
        texts.append(f"{text or '?'} ({confidence:.0%})")
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(drawn, (x1, y1), (x2, y2), (0, 200, 0), 2)
        (w, h), _ = cv2.getTextSize(text or "?", cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        y = max(y1 - 6, h + 6)
        cv2.rectangle(drawn, (x1, y - h - 6), (x1 + w + 4, y + 4), (0, 0, 0), -1)
        cv2.putText(drawn, text or "?", (x1 + 2, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imwrite(str(out / path.name), drawn)
    print(path.name, "->", ", ".join(texts) or "no plate found")
print("Saved in", out)
