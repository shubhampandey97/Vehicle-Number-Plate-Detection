import streamlit as st
import cv2
import easyocr
from ultralytics import YOLO
from PIL import Image
import numpy as np
import tempfile
import time
import pandas as pd
from pathlib import Path
from datetime import datetime
import pytesseract

# -------------------------- Config --------------------------
MODEL_PATH = r"D:\Guvi\Projects\major\NUMBER_PLATE_DETECTION\vehicle_plate_detection_model_best.pt"
GROUND_TRUTH = r"D:\Guvi\Projects\major\NUMBER_PLATE_DETECTION\dataset\annotations\ocr_gt.txt"

# Path for Tesseract (if installed on Windows)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Load YOLO model + EasyOCR
model = YOLO(MODEL_PATH)
reader = easyocr.Reader(['en'], gpu=True)

# Load ground truth OCR data (if available)
gt_dict = {}
try:
    with open(GROUND_TRUTH, "r") as f:
        for line in f.readlines():
            img_name, text = line.strip().split(maxsplit=1)
            gt_dict[img_name] = text
except FileNotFoundError:
    st.warning("⚠️ Ground truth file not found. OCR evaluation metrics unavailable.")

# Initialize logs and confidence scores
detection_log = []
confidence_scores = []

# Create log directory
LOG_DIR = Path(r"D:\Guvi\Projects\major\NUMBER_PLATE_DETECTION\runs\detection_log")
LOG_DIR.mkdir(parents=True, exist_ok=True)

st.title("🚗 Vehicle & Number Plate Detection with Dashboard & Experiments")

# -------------------------- Sidebar --------------------------
st.sidebar.header("Controls")
mode = st.sidebar.radio("Select Input Mode", ["Image", "Video", "Webcam", "Experiments"])
show_dashboard = st.sidebar.checkbox("Show Performance Dashboard", value=True)

# -------------------------- OCR Helpers --------------------------
def run_tesseract(plate):
    try:
        plate_resized = cv2.resize(plate, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(plate_resized, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        config = "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        text = pytesseract.image_to_string(thresh, config=config).strip()
        return text if text else "N/A"
    except Exception:
        return "N/A"

def run_ocr_pipeline(plate):
    ocr_easy = reader.readtext(plate, detail=0)
    if ocr_easy and len(ocr_easy[0]) > 2:
        return ocr_easy[0]
    return run_tesseract(plate)

# -------------------------- Detection --------------------------
def detect_and_evaluate(frame, filename=None, frame_id=None):
    start_time = time.time()
    results = model.predict(frame, conf=0.5, verbose=False)
    inf_time = time.time() - start_time

    detected_texts = []
    tp = fp = fn = tn = 0
    ocr_acc = None

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            label = model.names[cls]
            confidence_scores.append(float(box.conf[0]))

            if "number_plate" in label.lower() or "plate" in label.lower():
                pad = 10
                x1_pad = max(x1 - pad, 0)
                y1_pad = max(y1 - pad, 0)
                x2_pad = min(x2 + pad, frame.shape[1])
                y2_pad = min(y2 + pad, frame.shape[0])
                plate = frame[y1_pad:y2_pad, x1_pad:x2_pad]

                plate_text = run_ocr_pipeline(plate)
                detected_texts.append(plate_text)

                if filename and filename in gt_dict:
                    gt_text = gt_dict[filename]
                    if plate_text == gt_text:
                        tp += 1; ocr_acc = 1
                    elif plate_text != "N/A":
                        fp += 1; ocr_acc = 0
                    else:
                        fn += 1; ocr_acc = 0
                else:
                    fp += 1 if plate_text != "N/A" else 0

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, plate_text, (x1, y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255,0,0), 2)
                cv2.putText(frame, label, (x1, y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)

    detection_log.append({
        "Filename": filename if filename else f"Frame_{frame_id}",
        "Detected_Texts": ",".join(detected_texts),
        "Inference_Time(s)": round(inf_time,3),
        "OCR_Accuracy": ocr_acc,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn
    })

    return frame, inf_time, detected_texts, ocr_acc, tp, fp, fn, tn

# -------------------------- Dashboard --------------------------
def display_metrics(inf_time, detected_texts, ocr_acc=None, fp=0, fn=0):
    st.markdown(
        f"**Inference Time:** {inf_time:.3f}s  \n"
        f"**Detected Plate Texts:** {detected_texts}  \n"
        + (f"**OCR Accuracy:** {ocr_acc}  \n" if ocr_acc is not None else "")
        + f"**FP:** {fp} | **FN:** {fn}"
    )

def display_dashboard():
    if not detection_log:
        return
    total_frames = len(detection_log)
    avg_inf_time = round(sum([e['Inference_Time(s)'] for e in detection_log])/total_frames,3)
    ocr_values = [e["OCR_Accuracy"] for e in detection_log if e["OCR_Accuracy"] is not None]
    avg_ocr_acc = round(sum(ocr_values)/len(ocr_values),3) if ocr_values else None
    total_detected = sum([len(e["Detected_Texts"].split(",")) for e in detection_log])

    with st.expander("Performance Dashboard", expanded=show_dashboard):
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Avg Inference Time (s)", avg_inf_time)
        col2.metric("Frames Processed", total_frames)
        col3.metric("Avg OCR Accuracy", avg_ocr_acc if avg_ocr_acc is not None else "N/A")
        col4.metric("Total Detections", total_detected)
        if confidence_scores:
            st.line_chart(confidence_scores, height=200, use_container_width=True)

        df = pd.DataFrame(detection_log)
        st.markdown("**Confusion Metrics:**")
        st.dataframe(pd.DataFrame({
            "Predicted Positive": [df["TP"].sum(), df["FP"].sum()],
            "Predicted Negative": [df["FN"].sum(), df["TN"].sum()]
        }, index=["Actual Positive","Actual Negative"]))

# -------------------------- Main Display --------------------------
stframe = st.empty()
frame_id = 0

# -------------------------- Image Mode --------------------------
if mode == "Image":
    uploaded_file = st.file_uploader("Upload an Image", type=["jpg","jpeg","png"], key="img_upload")
    if uploaded_file:
        image = Image.open(uploaded_file)
        img = np.array(image)
        annotated_img, inf_time, detected_texts, ocr_acc, tp, fp, fn, tn = detect_and_evaluate(img, uploaded_file.name)
        stframe.image(annotated_img, width=600, channels="RGB")
        display_metrics(inf_time, detected_texts, ocr_acc, fp, fn)
        display_dashboard()

# -------------------------- Video Mode --------------------------
elif mode == "Video":
    uploaded_file = st.file_uploader("Upload a Video", type=["mp4","avi","mov"], key="vid_upload")
    if uploaded_file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        cap = cv2.VideoCapture(tfile.name)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (640,360))
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            annotated_frame, inf_time, detected_texts, ocr_acc, tp, fp, fn, tn = detect_and_evaluate(frame_rgb, frame_id=frame_id)
            frame_id += 1
            stframe.image(annotated_frame, channels="RGB", width=640)
            display_metrics(inf_time, detected_texts, ocr_acc, fp, fn)
            display_dashboard()
        cap.release()

# -------------------------- Webcam Mode --------------------------
elif mode == "Webcam":
    run_webcam = st.sidebar.checkbox("Start Webcam", key="start_webcam")
    stop_webcam = st.sidebar.button("Stop Webcam", key="stop_webcam")
    cap = cv2.VideoCapture(0)

    while run_webcam and not stop_webcam:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (640,360))
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        annotated_frame, inf_time, detected_texts, ocr_acc, tp, fp, fn, tn = detect_and_evaluate(frame_rgb, frame_id=frame_id)
        frame_id += 1
        stframe.image(annotated_frame, channels="RGB", width=640)
        display_metrics(inf_time, detected_texts, ocr_acc, fp, fn)
        display_dashboard()
    cap.release()

# -------------------------- Experiments Mode --------------------------
elif mode == "Experiments":
    st.header("🔬 Experimental Analysis")
    exp_choice = st.selectbox("Choose Experiment", [
        "Lighting Effect on Detection",
        "OCR Preprocessing",
        "YOLO Model Comparison",
        "OCR Engine Comparison",
        "Generalization Test (Vehicles, number plates, People)",
        "Confidence Threshold Optimization"
    ], key="experiment_select")

    file_type = st.radio("Select Input Type", ["Image", "Video"], key="exp_input_type")

    # -------------------- IMAGE EXPERIMENTS --------------------
    if file_type == "Image":
        uploaded_file_exp = st.file_uploader("Upload an Image for Experiment", type=["jpg","jpeg","png"], key="exp_upload")
        if uploaded_file_exp:
            frame = np.array(Image.open(uploaded_file_exp))

            if exp_choice == "Lighting Effect on Detection":
                brightness = st.slider("Brightness Adjustment", -50, 50, 0, key="bright_slider")
                frame_adj = cv2.convertScaleAbs(frame, alpha=1, beta=brightness)
                annotated_img, _, _, _, _, _, _, _ = detect_and_evaluate(frame_adj, uploaded_file_exp.name)
                st.image(annotated_img, caption=f"Detection with Brightness {brightness}", channels="RGB")

            elif exp_choice == "OCR Preprocessing":
                preprocess = st.radio("Preprocessing", ["None", "Grayscale", "Threshold", "CLAHE"], key="prep_radio")

                def preprocess_plate(plate, mode):
                    if mode == "Grayscale":
                        return cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
                    elif mode == "Threshold":
                        gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
                        _, th = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
                        return th
                    elif mode == "CLAHE":
                        gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
                        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                        return clahe.apply(gray)
                    return plate

                results = model.predict(frame, conf=0.5, verbose=False)
                for r in results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        label = model.names[int(box.cls[0])]
                        if "plate" in label.lower():
                            plate = frame[y1:y2, x1:x2]
                            plate_prep = preprocess_plate(plate, preprocess)
                            st.image(plate_prep, caption=f"Preprocessed Plate: {preprocess}")

            elif exp_choice == "YOLO Model Comparison":
                model_choice = st.radio("Choose Model", ["YOLOv8n", "YOLOv8s"], key="model_radio")
                st.info(f"Using {model_choice}")
                start = time.time()
                results = model.predict(frame, conf=0.5, verbose=False)
                end = time.time()
                annotated_img = results[0].plot()
                st.image(annotated_img, channels="BGR")
                st.write(f"Inference Time: {end-start:.3f}s")

            elif exp_choice == "OCR Engine Comparison":
                st.subheader("Compare EasyOCR vs Tesseract")
                results = model.predict(frame, conf=0.5, verbose=False)
                for r in results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        label = model.names[int(box.cls[0])]
                        if "plate" in label.lower():
                            plate = frame[y1:y2, x1:x2]
                            easy_text = reader.readtext(plate, detail=0)
                            easy_text = easy_text[0] if easy_text else "N/A"
                            tess_text = run_tesseract(plate)
                            col1, col2 = st.columns(2)
                            col1.image(plate, caption=f"EasyOCR → {easy_text}")
                            col2.image(plate, caption=f"Tesseract → {tess_text}")

            elif exp_choice == "Generalization Test (Vehicles, number plates, People)":
                results = model.predict(frame, conf=0.5, verbose=False)
                class_counts = {}
                for r in results:
                    for box in r.boxes:
                        label = model.names[int(box.cls[0])]
                        class_counts[label] = class_counts.get(label, 0) + 1
                if not class_counts:
                    st.warning("⚠️ No objects detected.")
                else:
                    st.bar_chart(pd.DataFrame.from_dict(class_counts, orient="index", columns=["Count"]))

            elif exp_choice == "Confidence Threshold Optimization":
                conf_thresh = st.slider("Confidence Threshold", 0.1, 0.9, 0.5, key="conf_slider")
                results = model.predict(frame, conf=conf_thresh, verbose=False)
                annotated_img = results[0].plot()
                st.image(annotated_img, channels="BGR", caption=f"Confidence = {conf_thresh}")

    # -------------------- VIDEO EXPERIMENTS --------------------
    elif file_type == "Video":
        uploaded_file_exp = st.file_uploader("Upload a Video for Experiment", type=["mp4","avi","mov"], key="exp_vid_upload")
        if uploaded_file_exp:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_file_exp.read())
            cap = cv2.VideoCapture(tfile.name)

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.resize(frame, (640,360))
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                if exp_choice == "Lighting Effect on Detection":
                    brightness = st.slider("Brightness Adjustment", -50, 50, 0, key="bright_slider_vid")
                    frame_rgb = cv2.convertScaleAbs(frame_rgb, alpha=1, beta=brightness)

                elif exp_choice == "OCR Preprocessing":
                    preprocess = st.radio("Preprocessing", ["None", "Grayscale", "Threshold", "CLAHE"], key="prep_radio_vid")

                    def preprocess_plate(plate, mode):
                        if mode == "Grayscale":
                            return cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
                        elif mode == "Threshold":
                            gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
                            _, th = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
                            return th
                        elif mode == "CLAHE":
                            gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
                            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                            return clahe.apply(gray)
                        return plate

                    results = model.predict(frame_rgb, conf=0.5, verbose=False)
                    for r in results:
                        for box in r.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            label = model.names[int(box.cls[0])]
                            if "plate" in label.lower():
                                plate = frame_rgb[y1:y2, x1:x2]
                                plate_prep = preprocess_plate(plate, preprocess)
                                st.image(plate_prep, caption=f"Preprocessed Plate ({preprocess})")

                elif exp_choice == "YOLO Model Comparison":
                    model_choice = st.radio("Choose Model", ["YOLOv8n", "YOLOv8s"], key="model_radio_vid")
                    st.info(f"Using {model_choice}")

                elif exp_choice == "OCR Engine Comparison":
                    st.subheader("Compare EasyOCR vs Tesseract")
                    results = model.predict(frame_rgb, conf=0.5, verbose=False)
                    for r in results:
                        for box in r.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            label = model.names[int(box.cls[0])]
                            if "plate" in label.lower():
                                plate = frame_rgb[y1:y2, x1:x2]
                                easy_text = reader.readtext(plate, detail=0)
                                easy_text = easy_text[0] if easy_text else "N/A"
                                tess_text = run_tesseract(plate)
                                col1, col2 = st.columns(2)
                                col1.image(plate, caption=f"EasyOCR → {easy_text}")
                                col2.image(plate, caption=f"Tesseract → {tess_text}")

                elif exp_choice == "Confidence Threshold Optimization":
                    conf_thresh = st.slider("Confidence Threshold", 0.1, 0.9, 0.5, key="conf_slider_vid")
                    results = model.predict(frame_rgb, conf=conf_thresh, verbose=False)
                    frame_rgb = results[0].plot()

                elif exp_choice == "Generalization Test (Vehicles, number plates, People)":
                    results = model.predict(frame_rgb, conf=0.5, verbose=False)
                    class_counts = {}
                    for r in results:
                        for box in r.boxes:
                            label = model.names[int(box.cls[0])]
                            class_counts[label] = class_counts.get(label, 0) + 1
                    if class_counts:
                        st.bar_chart(pd.DataFrame.from_dict(class_counts, orient="index", columns=["Count"]))

                annotated_frame, inf_time, detected_texts, _, _, _, _, _ = detect_and_evaluate(frame_rgb)
                stframe.image(annotated_frame, channels="RGB", width=640)
                display_metrics(inf_time, detected_texts)
                display_dashboard()
            cap.release()

# -------------------------- Save & Download Logs --------------------------
if detection_log:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = LOG_DIR / f"detection_log_{timestamp}.csv"
    df_log = pd.DataFrame(detection_log)
    df_log.to_csv(log_filename, index=False)
    st.success(f"✅ Detection log saved: {log_filename}")
    csv = df_log.to_csv(index=False).encode('utf-8')
    st.download_button("📥 Download Detection Logs", data=csv, file_name=log_filename.name, mime="text/csv")
