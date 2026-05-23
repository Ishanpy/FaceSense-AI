import cv2
from deepface import DeepFace

cap = cv2.VideoCapture(0)

frame_count = 0
process_every_n_frames = 5  # adjust: higher = faster, lower = more accurate
last_results = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    frame_count += 1

    if frame_count % process_every_n_frames == 0:
        try:
            results = DeepFace.find(
                img_path=small_frame,
                db_path="face_dataset",
                model_name="VGG-Face",
                enforce_detection=False
            )
            last_results = results[0] if len(results) > 0 else []
        except:
            last_results = []

    # Draw using last_results
    for _, row in getattr(last_results, "iterrows", lambda: [])():
        x = int(row["source_x"] * 2)
        y = int(row["source_y"] * 2)
        w = int(row["source_w"] * 2)
        h = int(row["source_h"] * 2)
        identity_path = row["identity"]

        if isinstance(identity_path, str) and identity_path.strip() != "":
            name = identity_path.split("\\")[-2]
            color = (0, 255, 0)
        else:
            name = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, name, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("Face Recognition System (Optimized)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
