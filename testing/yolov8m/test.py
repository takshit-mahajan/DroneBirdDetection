# file: live_detection.py

import cv2
from ultralytics import YOLO

# -------------------------------
# Load your trained model
# -------------------------------
model = YOLO("best.pt")

# -------------------------------
# Open webcam
# -------------------------------
cap = cv2.VideoCapture(0)

# Optional: set resolution (Jetson friendly)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Camera started... Press 'q' to exit")

# -------------------------------
# Live detection loop
# -------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = model(frame, verbose=False)

    # Plot detections on frame
    annotated_frame = results[0].plot()

    # Show output
    cv2.imshow("Drone/Bird Detection", annotated_frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------------------
# Cleanup
# -------------------------------
cap.release()
cv2.destroyAllWindows()