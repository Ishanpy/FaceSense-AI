from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")  # lightweight model
# model = YOLO("yolov8s.pt")  # small (better accuracy)

# model = YOLO("yolov8m.pt")  # medium (more accurate, slower)

cap = cv2.VideoCapture(0)  # try 1 if 0 doesn't work

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    results = model(frame,conf=0.5, stream=True)

    for r in results:
        frame = r.plot()

    cv2.imshow("Object Detection", frame)

    if cv2.waitKey(1) == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()
