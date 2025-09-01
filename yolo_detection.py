from ultralytics import YOLO
import cv2

# Load pre-trained YOLOv8 model (tiny version)
model = YOLO("yolov8n.pt")  # 'n' = nano model, small & fast

# Open webcam (0 = default camera)
cap = cv2.VideoCapture(0)

print("📷 Starting webcam. Press 'q' to quit.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLOv8 detection
    results = model(frame)

    # Plot results on the frame
    annotated_frame = results[0].plot()

    # Show result
    cv2.imshow("YOLOv8 Human Detection", annotated_frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release everything
cap.release()
cv2.destroyAllWindows()
