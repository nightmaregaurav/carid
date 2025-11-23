import cv2
from ultralytics import YOLO

# Step 1: Car detector (COCO pretrained)
car_model = YOLO("yolov8n.pt")

# Step 2: License plate detector (pretrained custom model)
plate_model = YOLO("license_plate_detector.pt")

def main():
    # cap = cv2.VideoCapture(0)   # 0 = webcam. Replace with file path if needed.
    cap = cv2.VideoCapture("license_plate_detection_test.mp4")   # For video file input

    if not cap.isOpened():
        print("Error: Could not open video feed.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # First model detects CAR
        car_results = car_model(frame, imgsz=640)

        for result in car_results:
            for box in result.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Car class ID in COCO = 2
                if cls == 2 and conf > 0.5:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, "Car", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    # Crop car area for license plate detection
                    car_crop = frame[y1:y2, x1:x2]

                    # Run license-plate detection only inside the car crop
                    plate_results = plate_model(car_crop, imgsz=640)

                    for pr in plate_results:
                        for pbox in pr.boxes:
                            px1, py1, px2, py2 = map(int, pbox.xyxy[0])

                            # Convert plate coordinates back to global frame coords
                            gx1 = x1 + px1
                            gy1 = y1 + py1
                            gx2 = x1 + px2
                            gy2 = y1 + py2

                            cv2.rectangle(frame, (gx1, gy1), (gx2, gy2), (255, 255, 0), 2)
                            cv2.putText(frame, "Plate", (gx1, gy1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("Car + Plate Detection", frame)

        if cv2.waitKey(1) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
