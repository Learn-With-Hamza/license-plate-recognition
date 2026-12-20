"""Step 2: train our own YOLOv8 model on the clean dataset.

    python 2_train.py                 full training
    python 2_train.py --epochs 1      quick check that everything works
"""

import argparse
import platform
import shutil

import torch
from ultralytics import YOLO

from plate_reader import DATASET, OUR_MODEL, ROOT

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--batch", type=int, default=8)
parser.add_argument("--device", help="cpu, mps (Apple chip) or 0 (NVIDIA)")
args = parser.parse_args()

if args.device is None:
    args.device = ("0" if torch.cuda.is_available()
                   else "mps" if torch.backends.mps.is_available()
                   and platform.machine() == "arm64" else "cpu")
print("Training on:", args.device)

data = str(DATASET / "data.yaml")
model = YOLO("yolov8n.pt")  # already trained on COCO, we fine tune it on plates
model.train(data=data, epochs=args.epochs, batch=args.batch, imgsz=640,
            patience=15, seed=42, device=args.device,
            project=str(ROOT / "runs"), name="train")

OUR_MODEL.parent.mkdir(exist_ok=True)
shutil.copy(model.trainer.best, OUR_MODEL)
print("Saved our model:", OUR_MODEL)
