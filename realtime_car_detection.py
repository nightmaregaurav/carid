import cv2
from ultralytics import YOLO

# Load YOLO model (pretrained on COCO which includes cars)
model = YOLO("yolov8n.pt")

def main():
    # cap = cv2.VideoCapture(0)   # 0 = webcam. Replace with file path if needed.
    cap = cv2.VideoCapture("license_plate_detection_test.mp4")   # For video file input

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run YOLO detection
        results = model(frame, imgsz=640)

        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Only show cars (class id 2 in COCO)
                if cls == 2:  # car
                    label = f"Car {conf:.2f}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("Real-time Car Detection", frame)

        if cv2.waitKey(1) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
