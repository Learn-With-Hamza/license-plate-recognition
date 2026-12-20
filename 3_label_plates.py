"""Step 3: cut out every plate in the test set so we can write its real text.

Creates ground_truth.csv and a plate_crops folder. Open each crop, look at it,
and type the real plate number in the "text" column. If even you cannot read
it, write UNREADABLE. Do not copy the OCR answer, because this file is what we
check the OCR against.

    python 3_label_plates.py
"""

import csv

import cv2

from plate_reader import DATASET, ROOT, crop_plate, load_true_boxes

csv_path = ROOT / "ground_truth.csv"
if csv_path.exists():
    raise SystemExit("ground_truth.csv already exists, so nothing was changed.")

crops = ROOT / "plate_crops"
crops.mkdir(exist_ok=True)
rows = []
for path in sorted((DATASET / "test" / "images").glob("*.png")):
    image = cv2.imread(str(path))
    height, width = image.shape[:2]
    label = DATASET / "test" / "labels" / f"{path.stem}.txt"
    for i, box in enumerate(load_true_boxes(label, width, height)):
        crop = crop_plate(image, box)
        crop = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(crops / f"{path.stem}_{i}.png"), crop)
        rows.append([path.name, i, ""])

with open(csv_path, "w", newline="") as f:
    csv.writer(f).writerows([["image", "plate_no", "text"], *rows])
print(f"{len(rows)} plates to label. Fill in {csv_path}")
