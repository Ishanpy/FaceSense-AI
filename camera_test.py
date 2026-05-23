import cv2

cap = cv2.VideoCapture(0)  # If not working, try 1 or 2

while True:
    ret, frame = cap.read()
    cv2.imshow("Phone Camera", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
