# License Plate Detection and Recognition

CS344 Artificial Intelligence Lab, Air University Islamabad (BSCS ev V B)

| Name | Roll no. | Main part |
|---|---|---|
| Hamza Sohail | 242701 | YOLOv8 training and tuning, pipeline code |
| Abdullah Haider | 242839 | Dataset preparation, plate text labelling |
| Anzar Shah | 242824 | OCR preprocessing, EasyOCR vs Tesseract, report |

The program finds the number plate in a car photo with YOLOv8, crops it, cleans
it with OpenCV and reads the text with EasyOCR or Tesseract.

## Setup (Mac)

```bash
brew install tesseract
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The photos and model files are not on GitHub. Download the
[Kaggle dataset](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection).
Step 1 expects it already converted to YOLO format in a `CarDataset` folder
(`train`, `valid` and `test`, each with `images` and `labels`).

## How to run

```bash
python 1_prepare_dataset.py     # remove repeated photos, split 80/10/10
python 2_train.py               # train our own model
python 3_label_plates.py        # makes ground_truth.csv, fill in the plate text
python 4_evaluate.py            # measure the detector and the OCR
python 5_demo.py car.jpg        # run everything on one photo
```

## Who works on which part

| Member | Files to know | What to explain in the viva |
|---|---|---|
| Hamza | `2_train.py`, `5_demo.py`, `plate_reader.py` (`crop_plate`, `default_model`) | why YOLOv8, transfer learning, epochs and early stopping, precision, recall and mAP, how the demo joins the steps |
| Abdullah | `1_prepare_dataset.py`, `3_label_plates.py`, `ground_truth.csv` | the 134 repeated photos and how MD5 found them, the 80/10/10 split, the YOLO label format, how the answer key was made, the Pakistani photos |
| Anzar | `plate_reader.py` (`preprocess`, `run_easyocr`, `run_tesseract`, `read_plate`), `4_evaluate.py` | the 4 cleaning methods, why the most confident reading is kept, edit distance, EasyOCR vs Tesseract results |

## Results

Baseline model on the original test photos:

| Test photos | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| All 44 | 0.857 | 0.836 | 0.888 | 0.551 |
| 21 also in training | 0.993 | 1.000 | 1.000 | 0.673 |
| 23 not in training | 0.766 | 0.735 | 0.800 | 0.469 |

Our model, trained on the clean dataset (299 different photos, split into 239
train, 29 validation and 31 test). Training stopped early after 29 epochs and
the best epoch was 14.

| Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Validation (29 photos, 35 plates) | 0.842 | 0.800 | 0.849 | 0.477 |
| Test (31 photos, 31 plates) | 0.744 | 0.871 | 0.808 | 0.499 |

Our target was 0.85 mAP50 on the test set, so we are a little below it.

OCR on the 28 readable plates in the test set (3 more were too blurry to read).
The plates were cropped with the true boxes, so this measures only the OCR:

| Method | EasyOCR fully correct | EasyOCR characters | Tesseract fully correct | Tesseract characters |
|---|---|---|---|---|
| Gray | 10/28 | 76.3% | 6/28 | 48.0% |
| Otsu | 7/28 | 61.6% | 2/28 | 44.4% |
| Inverted Otsu | 8/28 | 61.1% | 3/28 | 43.4% |
| Adaptive | 6/28 | 65.7% | 1/28 | 25.8% |
| Most confident of the four | 12/28 | 69.2% | 7/28 | 49.5% |

EasyOCR was better than Tesseract with every method. The test set is small, so
one plate changes the fully correct score by about 3.6%.

## Test on Pakistani plates

We took 16 photos of real Pakistani cars and bikes in an underground parking
area (ICT, Punjab, Sindh and KPK plates). The photos are not on GitHub. The
model was not retrained, so this shows how well it works on plates it was
never trained on.

| Group | Photos | Plate found | Fully correct |
|---|---|---|---|
| Cars | 10 | 9 | 5 |
| Bikes | 6 | 4 | 0 |
| All | 16 | 13 | 5 |

Main reasons for mistakes:

- Bike plates have two lines, so the OCR read only one line or put them in the
  wrong order (SGK 9995 read as 99, AWO 905 read as 905AMD).
- Sideways or tilted plates were not found at all.
- One wrong character spoils the plate (FT2994 read as FT2094, NY911 as MY911).
- The logo between T and 8524 split the plate, so only 8524 was read.
- A "Paid Parking" sign was detected as a plate and read with 100% confidence.
