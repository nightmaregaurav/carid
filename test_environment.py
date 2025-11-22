import cv2
from ultralytics import YOLO
import easyocr
import torch

print("OpenCV version:", cv2.__version__)
print("YOLO loaded:", YOLO("yolov8n.pt"))
print("Torch version:", torch.__version__)

reader = easyocr.Reader(["en"])
print("EasyOCR loaded.")
