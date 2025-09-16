# from ultralytics import YOLO

# def run_detection(image_path):
#     model = YOLO("models/vehicle_plate_detector/weights/best.pt")
#     results = model(image_path, save=True, conf=0.1)

#     for r in results:
#         print(r.boxes)
#         r.show()  # show annotated image

# if __name__ == "__main__":
#     run_detection("Data/images/val/20230516_154219.jpg")


from ultralytics import YOLO
import cv2

def run_detection_image(image_path):
    model = YOLO(r"D:\Guvi\Projects\major\NUMBER_PLATE_DETECTION\vehicle_plate_detection_model_best.pt")
    results = model(image_path, save=True, conf=0.1)

    for r in results:
        print(r.boxes)
        r.show()  # Show annotated image

def run_detection_video(video_path, save_output=False):
    model = YOLO(r"D:\Guvi\Projects\major\NUMBER_PLATE_DETECTION\vehicle_plate_detection_model_best.pt")
    cap = cv2.VideoCapture(video_path)

    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter('output_video.mp4', fourcc, 30.0, (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ))

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        results = model(frame, conf=0.1)
        annotated_frame = results[0].plot()  # Get annotated frame

        cv2.imshow("YOLO Detection", annotated_frame)

        if save_output:
            out.write(annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if save_output:
        out.release()
    cv2.destroyAllWindows()

def run_detection_webcam(save_output=False):
    model = YOLO(r"D:\Guvi\Projects\major\NUMBER_PLATE_DETECTION\vehicle_plate_detection_model_best.pt")
    cap = cv2.VideoCapture(0)  # Use 0 for default webcam

    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter('webcam_output.mp4', fourcc, 30.0, (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=0.1)
        annotated_frame = results[0].plot()  # Get annotated frame

        cv2.imshow("YOLO Webcam Detection", annotated_frame)

        if save_output:
            out.write(annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if save_output:
        out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # For image detection
    # run_detection_image(r"D:\Guvi\Projects\major\NUMBER_PLATE_DETECTION\dataset\images\val\3e66598f-11-D_Q_NP_3941-MLM4882174000_082013-Q_jpg.rf.d38c91456bef823da5e9ab84342e3c3d.jpg")
    
    # For video detection
    # run_detection_video(r"C:\Users\shubh\Downloads\2103099-uhd_3840_2160_30fps.mp4", save_output=True)

    # For webcam detection
    run_detection_webcam(save_output=False)
