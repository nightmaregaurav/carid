from typing import Dict, List
import argparse
import argcomplete
import cv2
from ultralytics import YOLO
import time
import csv
import os
from logging.handlers import TimedRotatingFileHandler
import logging
from paddleocr import PaddleOCR
import pytesseract
import easyocr


# configuration variables
car_model = YOLO("yolov8n.pt")
plate_model = YOLO("license_plate_detector.pt")
LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "plates.csv")
PLATE_MEMORY_DURATION = 3  # seconds
IOU_THRESHOLD = 0.5


# memory variables
recent_plates: List[Dict] = []  # each entry: {"bbox": [x1, y1, x2, y2], "timestamp": float, "text": str}


def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
    area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
    union_area = area1 + area2 - inter_area

    if union_area == 0:
        return 0
    return inter_area / union_area


def log_plate(plate_text, log_handler):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    current_file = log_handler.baseFilename
    with open(current_file, "a", newline="") as f:
        log_writer = csv.writer(f)
        log_writer.writerow([timestamp, plate_text])


def read_plate_text(plate_crop, ocr_engine, paddle_reader, easyocr_reader):
    if ocr_engine == "paddleocr":
        return read_plate_text_paddle_ocr(plate_crop, paddle_reader)
    elif ocr_engine == "tesseract":
        return read_plate_text_tesseract(plate_crop)
    elif ocr_engine == "easyocr":
        return read_plate_text_easy_ocr(plate_crop, easyocr_reader)
    else:
        return ""


def read_plate_text_paddle_ocr(plate_crop, reader):
    # PaddleOCR expects RGB images
    rgb_crop = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2RGB)
    result = reader.predict(rgb_crop)
    # result is list of detection; contains 'rec_texts' key for recognized texts, which is a list of lines
    if result and len(result) > 0 and len(result[0]["rec_texts"]) > 0:
        text = result[0]["rec_texts"][0]
        return text.strip().upper()
    return ""


def read_plate_text_tesseract(plate_crop):
    # Convert to grayscale and threshold for better accuracy
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Config: only uppercase letters and digits
    config = r'--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
    text = pytesseract.image_to_string(thresh, config=config)
    return text.strip().upper()


def read_plate_text_easy_ocr(plate_crop, reader):
    ocr_results = reader.readtext(plate_crop)
    return " ".join([r[1] for r in ocr_results]).strip().upper()


def main():
    parser = argparse.ArgumentParser(
        description="Runs car ID and license plate recognition on a video feed.",
        add_help=False,
    )

    parser.add_argument(
        "-h", "--help",
        action="help",
        help="Show help message and exit.",
    )

    parser.add_argument(
        "-o", "--ocr-engine",
        choices=["paddleocr", "tesseract", "easyocr"],
        default="paddleocr",
        help="OCR engine to use for license plate recognition (default: paddleocr)"
    )

    parser.add_argument(
        "-f", "--video-feed",
        type=str,
        default="0",
        help="Video feed source. Use webcam index or file path (default: 0 for webcam0)"
    )

    argcomplete.autocomplete(parser, always_complete_options=False)
    args = parser.parse_args()

    paddle_ocr_reader = None
    easy_ocr_reader = None
    if args.ocr_engine == "paddleocr":
        paddle_ocr_reader = PaddleOCR(use_angle_cls=True, lang="en")
    elif args.ocr_engine == "easyocr":
        easy_ocr_reader = easyocr.Reader(["en"])

    os.makedirs(LOG_DIR, exist_ok=True)
    logger = logging.getLogger("PlateLogger")
    logger.setLevel(logging.INFO)
    log_handler = TimedRotatingFileHandler(LOG_FILE, when="M", interval=15, backupCount=10, utc=True)
    log_handler.suffix = "%Y%m%d_%H%M.csv"
    logger.addHandler(log_handler)
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["timestamp", "plate_text"])

    if args.video_feed.isdigit():
        cap = cv2.VideoCapture(int(args.video_feed))
    else:
        cap = cv2.VideoCapture(args.video_feed)

    if not cap.isOpened():
        print("Error: Could not open video feed.")
        return

    prev_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        curr_time = time.time()
        delta = curr_time - prev_time
        prev_time = curr_time
        fps = 1 / delta if delta > 0 else 0

        # Detect cars from the frame
        car_results = car_model(frame, imgsz=640)

        for result in car_results:
            for box in result.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Car class ID in COCO = 2
                if cls == 2 and conf > 0.5:
                    # Crop car for license plate detection
                    car_crop = frame[y1:y2, x1:x2]

                    # Detect license plates within the car crop
                    plate_results = plate_model(car_crop, imgsz=640)

                    for pr in plate_results:
                        for pbox in pr.boxes:
                            px1, py1, px2, py2 = map(int, pbox.xyxy[0])

                            # Convert plate coordinates from the cropped car frame to global frame
                            gx1, gy1 = x1 + px1, y1 + py1
                            gx2, gy2 = x1 + px2, y1 + py2
                            plate_box = [gx1, gy1, gx2, gy2]

                            # Cleanup old memory
                            recent_plates[:] = [p for p in recent_plates if time.time() - p["timestamp"] < PLATE_MEMORY_DURATION]

                            # Check overlap with recent plates
                            matched_entry = None
                            for p in recent_plates:
                                if compute_iou(plate_box, p["bbox"]) > IOU_THRESHOLD:
                                    matched_entry = p
                                    break

                            if matched_entry:
                                plate_text = matched_entry["text"]
                                # Update timestamp so memory persists while visible
                                matched_entry["timestamp"] = time.time()
                            else:
                                # For new plate, run the OCR
                                plate_crop = car_crop[py1:py2, px1:px2]
                                plate_text = read_plate_text(
                                    plate_crop,
                                    ocr_engine="paddleocr",
                                    paddle_reader=paddle_ocr_reader,
                                    easyocr_reader=easy_ocr_reader
                                )
                                # Save to recent plates
                                recent_plates.append({"bbox": plate_box, "timestamp": time.time(), "text": plate_text})
                                if plate_text:
                                    log_plate(plate_text, log_handler)

                            # Draw bounding box around license plate and put detected text
                            plate_text_banner = f": ({plate_text})" if plate_text else ""
                            cv2.rectangle(frame, (gx1, gy1), (gx2, gy2), (255, 255, 0), 2)
                            cv2.putText(frame, "Plate" + plate_text_banner, (gx1, gy1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

                    # Draw bounding box around car at last
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, "Car", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Display FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        cv2.imshow("CarId", frame)
        if cv2.waitKey(1) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
