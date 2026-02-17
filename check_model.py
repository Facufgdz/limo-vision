from ultralytics import YOLO
import sys

try:
    model = YOLO("best.pt")
    print(f"Model Task: {model.task}")
    # Try to see if it can segment
    results = model.predict(source=None, imgsz=640) # just to initialize if possible
except Exception as e:
    print(f"Error loading model: {e}")
