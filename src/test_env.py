from ultralytics import YOLO
import cv2, pyspark

print("OpenCV :", cv2.__version__)
print("PySpark :", pyspark.__version__)
model = YOLO("yolov8n.pt")
print("YOLO OK, classes :", len(model.names))