"""Step 1: make a clean dataset with no repeated images.

The original split has the same photo in train and test under different names,
which makes the test score look better than it really is. This script keeps one
copy of each photo and then splits again 80/10/10.

It only reads the original dataset. It never deletes or changes it.

    python 1_prepare_dataset.py
    python 1_prepare_dataset.py --source "/path/to/CarDataset"
"""

import argparse
import hashlib
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import yaml

from plate_reader import DATASET, ROOT

parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path,
                    default=ROOT.parent / "license plate project" / "CarDataset")
args = parser.parse_args()

if DATASET.exists():
    raise SystemExit(f"{DATASET} already exists. Rename it first if you want a new one.")

# Group images that have exactly the same pixels, whatever the file name is
groups = defaultdict(list)
for image in sorted(args.source.glob("*/images/*.png")):
    label = image.parent.parent / "labels" / f"{image.stem}.txt"
    pixels = cv2.imread(str(image))
    if label.exists() and pixels is not None:
        groups[hashlib.md5(pixels.tobytes()).hexdigest()].append((image, label))
if not groups:
    raise SystemExit(f"No images found in {args.source}")

total = sum(len(g) for g in groups.values())
leaked = sum(1 for g in groups.values() for image, _ in g
             if image.parts[-3] == "test"
             and any(other.parts[-3] == "train" for other, _ in g))
print(f"Images found:            {total}")
print(f"Different images:        {len(groups)}")
print(f"Old test images that were also in train: {leaked}")

# Keep one copy of each. If the labels differ, keep the one with most boxes.
unique = [max(g, key=lambda pair: len(pair[1].read_text().split()))
          for g in groups.values()]
unique.sort(key=lambda pair: pair[0].name)
random.Random(42).shuffle(unique)  # fixed seed, so everyone gets the same split

n_train = int(len(unique) * 0.8)
n_valid = int(len(unique) * 0.1)
splits = {"train": unique[:n_train],
          "valid": unique[n_train:n_train + n_valid],
          "test": unique[n_train + n_valid:]}

for name, pairs in splits.items():
    (DATASET / name / "images").mkdir(parents=True)
    (DATASET / name / "labels").mkdir(parents=True)
    for image, label in pairs:
        shutil.copy(image, DATASET / name / "images" / image.name)
        shutil.copy(label, DATASET / name / "labels" / label.name)
    print(f"{name:5s} {len(pairs)} images")

(DATASET / "data.yaml").write_text(yaml.safe_dump({
    "path": str(DATASET), "train": "train/images", "val": "valid/images",
    "test": "test/images", "nc": 1, "names": ["licence"]}))
print(f"Saved in {DATASET}")
