import cv2
import os
import pandas as pd
from datetime import datetime
from ultralytics import YOLO
from ocr import read_plate

# ===============================
# Load Model
# ===============================
model = YOLO("models/license_plate_detector.pt")

# ===============================
# Output Folder
# ===============================
os.makedirs("output/plates", exist_ok=True)

csv_file = "output/detected_plates.csv"

if not os.path.exists(csv_file):
    pd.DataFrame(columns=["Time", "Plate Number"]).to_csv(csv_file, index=False)

saved_plates = set()

# ===============================
# Vehicle Counter
# ===============================
vehicle_count = 0
counted_vehicles = set()

# ===============================
# Open Video
# ===============================
cap = cv2.VideoCapture("test.mp4")

frame_count = 0

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    frame = cv2.resize(frame, (960, 540))

    results = model.predict(
        frame,
        conf=0.4,
        imgsz=416,
        verbose=False
    )

    for result in results:

        for box in result.boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # ----------------------------
            # Vehicle Counting
            # ----------------------------
            vehicle_id = f"{x1//30}_{y1//30}"

            if vehicle_id not in counted_vehicles:
                counted_vehicles.add(vehicle_id)
                vehicle_count += 1

            # ----------------------------
            # Draw Box
            # ----------------------------
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            plate = frame[y1:y2, x1:x2]

            if plate.size == 0:
                continue

            plate_number = ""

            if frame_count % 5 == 0:

                plate_number = read_plate(plate)
                plate_number = plate_number.replace(" ", "").upper()

                if len(plate_number) >= 6:

                    if plate_number not in saved_plates:

                        saved_plates.add(plate_number)

                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                        image_path = f"output/plates/{plate_number}_{timestamp}.jpg"

                        cv2.imwrite(image_path, plate)

                        df = pd.DataFrame({
                            "Time": [datetime.now()],
                            "Plate Number": [plate_number]
                        })

                        df.to_csv(
                            csv_file,
                            mode="a",
                            header=False,
                            index=False
                        )

                        print("Detected:", plate_number)

            cv2.putText(
                frame,
                plate_number,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

    # ===============================
    # Show Vehicle Count
    # ===============================
    cv2.putText(
        frame,
        f"Vehicle Count : {vehicle_count}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,255),
        2
    )

    cv2.imshow("Automatic Number Plate Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()