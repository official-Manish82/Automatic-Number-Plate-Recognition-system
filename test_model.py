from ultralytics import YOLO

model = YOLO("models/license_plate_detector.pt")

print("Model loaded successfully!")

print(model.names)