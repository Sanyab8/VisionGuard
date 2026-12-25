import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture("sample.mp4")

while True:
    success, frame = cap.read()

    if not success:
        break

    results = model(frame, verbose=False)

    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist() 
        class_id = int(box.cls.item())
        confidence = box.conf.item()
        class_name = model.names[class_id]

        print(class_name, confidence, x1, y1, x2, y2)

        
    annotated_frame = results[0].plot()

    cv2.imshow("VisionGuard", annotated_frame)

    if cv2.waitKey(1) == ord("q"):
        break

    cv2.waitKey(0)

cap.release()
cv2.destroyAllWindows()