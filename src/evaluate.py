import time
import cv2
import easyocr
import numpy as np
from ultralytics import YOLO
from pathlib import Path

# --------------------------
# Config
# --------------------------
MODEL_PATH = r"D:\Guvi\Projects\major\NUMBER_PLATE_DETECTION\vehicle_plate_detection_model_best.pt"
DATASET_TEST = r"D:\Guvi\Projects\major\NUMBER_PLATE_DETECTION\dataset\images\test"

# --------------------------
# Load Model + OCR
# --------------------------
print(f"Loading YOLO model from {MODEL_PATH} ...")
model = YOLO(MODEL_PATH)
reader = easyocr.Reader(['en'], gpu=True)

# --------------------------
# 1. YOLO Validation (mAP, IoU, FP/FN)
# --------------------------
print("\n--- Detection Metrics ---")
metrics = model.val(data=r"D:\Guvi\Projects\major\NUMBER_PLATE_DETECTION\dataset\data.yaml")
print(f"mAP@0.5      : {metrics.box.map50:.3f}")
print(f"mAP@0.5:0.95 : {metrics.box.map:.3f}")
print(f"Precision    : {metrics.box.mp:.3f}")
print(f"Recall       : {metrics.box.mr:.3f}")

# --------------------------
# 2. OCR Predictions on Test Images
# --------------------------
print("\n--- OCR Predictions ---")
test_dir = Path(DATASET_TEST)
test_images = list(test_dir.glob("*.jpg")) + list(test_dir.glob("*.png")) + list(test_dir.glob("*.jpeg"))

if not test_images:
    print("No test images found in:", DATASET_TEST)
else:
    for img_path in test_images:
        results = model.predict(str(img_path), conf=0.5, verbose=False)
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]
                if "plate" in label.lower():  # only number plates
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    plate = r.orig_img[y1:y2, x1:x2]
                    if plate.size > 0:
                        ocr = reader.readtext(plate)
                        plate_text = ocr[0][1] if ocr else "N/A"
                        print(f"{img_path.name} | Detected Plate Text: {plate_text}")

# --------------------------
# 3. Inference Time
# --------------------------
print("\n--- Inference Speed ---")
if test_images:
    sample_img = str(test_images[0])
    start = time.time()
    _ = model.predict(sample_img, conf=0.5, verbose=False)
    end = time.time()
    print(f"Inference Time: {end - start:.3f} seconds per image")
