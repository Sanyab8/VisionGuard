import cv2

cap = cv2.VideoCapture("sample.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)
delay = max(1, int(1000 / fps)) if fps > 0 else 33

while True:
    success, frame = cap.read()

    if not success:
        break

    cv2.imshow("VisionGuard", frame)

    if cv2.waitKey(delay) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()