````markdown
# 🚗 Vehicle & Number Plate Detection App

This project is a **Streamlit-based web app** that performs:
- Vehicle & number plate detection using **YOLOv8**  
- OCR on number plates using **EasyOCR + Tesseract**  
- Performance dashboard with inference time, OCR accuracy, and logs  
- Experiments (lighting effect, OCR preprocessing, model comparison, etc.)  

---

## 📂 Project Structure
D:.
│
├───dataset
│   ├───annotations
│   ├───images
│   │   ├───train
│   │   ├───val
│   │   └───test
│   ├───labels
│   │   ├───train
│   │   ├───val
│   │   └───test
│   └───data.yaml
│
│
├───eda_report
│
├───runs
│   │
│   ├───detect
│   │   ├───predict
│   │   └───val
│   └───detection_log
│
├───src
│   │
│   ├───eda
│   │   ├───class_Frequency_Distribution.py
│   │   ├───Image_Quality_Analysis
│   │   ├───Lighting_Conditions_Weather_Variability.py
│   │   ├───stats.py
│   │   └───show.ipynb
│   ├───detect.py
│   ├───evaluate.py
│   ├───splt_dataset.py
│   └───training.ipynb
│
├───app.py
├───requirements.txt
├───README.md
├───.gitignore
├───vehicle_plate_detection_model_best.pt   
└───env_number_plate_detection

1. Clone the repository
2. Create a virtual environment:
    conda create --prefix "D:\Guvi\Projects\major\NUMBER_PLATE_DETECTION\env_number_plate_detection" python=3.10 -y
    conda activate D:\Guvi\Projects\major\NUMBER_PLATE_DETECTION\env_number_plate_detection
3. Install dependencies:
    pip install -r requirements.txt

📊 Features

1. Detect vehicles and number plates
2. Extract text from number plates with OCR
3. View performance dashboard (TP, FP, FN, inference time, accuracy)
    Project Evaluation Metrics: 
        ● Mean Average Precision (mAP): Measures detection accuracy across different 
        IoU thresholds. 
        ● Intersection over Union (IoU): Evaluates the overlap between predicted and 
        actual bounding boxes. 
        ● OCR Text Accuracy: Assesses the correctness of extracted plate numbers. 
        ● False Positive/False Negative Rate: Ensures minimal incorrect detections. 
        ● Inference Time: Measures the speed of detection to validate real-time 
        processing capabilities.
4. Experiment with OCR methods, lighting, and model comparison
   Questions to be Answered (OpenCV Computer Vision): 
         1. How well can the model detect number plates and vehicles under poor lighting 
         conditions? 
         2. What preprocessing techniques best enhance OCR accuracy for different plate 
         types? 
         3. How does YOLO's performance compare to alternative object detection 
         frameworks? 
         4. What level of accuracy is achievable for text extraction using Tesseract vs. 
         EasyOCR? 
         5. Can the model generalize well to different vehicles and can it detect people as 
         well? 
         6. What are the optimal bounding box threshold values to minimize false positives? 
5. Export detection logs as CSV

🧠 Model
1. YOLOv8 custom-trained model: vehicle_plate_detection_model_best.pt https://drive.google.com/file/d/1pgR6WYMRcIfBtVeO6FdPuhSxZjihBMvR/view?usp=sharing
2. Place it in the project root folder or update the path in app.py.

DEMO VIDEO LINK:    https://drive.google.com/file/d/161pf1ZyrDI1cULjH3iTAU6fN2wIdiJ9q/view?usp=sharing
