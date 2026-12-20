"""Shared functions: find the plate (YOLO), clean it (OpenCV), read it (OCR)."""

from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
BASELINE_MODEL = ROOT / "models" / "baseline.pt"
OUR_MODEL = ROOT / "models" / "ours.pt"

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
METHODS = ["gray", "otsu", "inverted", "adaptive"]
ENGINES = ["easyocr", "tesseract"]

_easyocr_reader = None  # loaded once, because loading is slow


def default_model():
    """Use our own trained model if it exists, otherwise the baseline."""
    return OUR_MODEL if OUR_MODEL.exists() else BASELINE_MODEL


def clean_text(text):
    """Keep only capital letters and digits, so 'hr-26 bc' becomes 'HR26BC'."""
    return "".join(c for c in text.upper() if c in LETTERS)


def crop_plate(image, box, pad=4):
    """Cut the plate out of the image with a few extra pixels around it."""
    x1, y1, x2, y2 = [int(v) for v in box]
    height, width = image.shape[:2]
    return image[max(0, y1 - pad):min(height, y2 + pad),
                 max(0, x1 - pad):min(width, x2 + pad)]


def preprocess(crop, method):
    """Make the crop bigger and turn it into a cleaner black and white image."""
    scale = max(1.0, 100 / crop.shape[0])  # OCR is bad at tiny text
    big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)

    if method == "gray":
        return gray
    if method == "otsu":       # picks the black/white cut-off by itself
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    if method == "inverted":   # for light text on a dark plate
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    if method == "adaptive":   # for shadows and uneven light
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 31, 10)
    raise ValueError(f"Unknown method: {method}")


def run_easyocr(image):
    global _easyocr_reader
    if _easyocr_reader is None:
        import easyocr
        _easyocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    parts = _easyocr_reader.readtext(image)
    if parts:
        # The plate number is the biggest text. Drop small text like state
        # names and slogans. p[0] is the box, corners 0 and 2 are opposite.
        heights = [p[0][2][1] - p[0][0][1] for p in parts]
        parts = [p for p, h in zip(parts, heights) if h >= 0.6 * max(heights)]
    text = clean_text("".join(p[1] for p in parts))
    confidence = sum(p[2] for p in parts) / len(parts) if parts else 0.0
    return text, confidence


def run_tesseract(image):
    import pytesseract
    config = f"--oem 3 --psm 7 -c tessedit_char_whitelist={LETTERS}"
    data = pytesseract.image_to_data(image, config=config,
                                     output_type=pytesseract.Output.DICT)
    words = [(t, float(c)) for t, c in zip(data["text"], data["conf"])
             if clean_text(t) and float(c) >= 0]
    text = clean_text("".join(t for t, _ in words))
    confidence = sum(c for _, c in words) / len(words) / 100 if words else 0.0
    return text, confidence


def read_plate(crop, engine="easyocr", method="best"):
    """Return (text, confidence).

    method="best" tries all four versions of the image and keeps the one the
    OCR is most confident about.
    """
    run = {"easyocr": run_easyocr, "tesseract": run_tesseract}[engine]
    methods = METHODS if method == "best" else [method]
    results = [run(preprocess(crop, m)) for m in methods]
    results = [r for r in results if len(r[0]) >= 2] or [("", 0.0)]
    return max(results, key=lambda r: r[1])


def load_true_boxes(label_path, width, height):
    """Read a YOLO label file and convert it to pixel boxes (x1, y1, x2, y2)."""
    boxes = []
    for line in Path(label_path).read_text().splitlines():
        if line.strip():
            _, cx, cy, w, h = map(float, line.split())
            boxes.append(((cx - w / 2) * width, (cy - h / 2) * height,
                          (cx + w / 2) * width, (cy + h / 2) * height))
    return boxes
