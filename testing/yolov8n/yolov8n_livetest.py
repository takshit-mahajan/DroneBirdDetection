# file name: benchmark_model.py
# Use same code for YOLOv8n / YOLOv8s / YOLOv8m
# Just change model path

import cv2
import time
from ultralytics import YOLO

# -----------------------------------
# CHANGE MODEL FILE HERE
# -----------------------------------
model = YOLO("best.pt")

# -----------------------------------
# Webcam
# -----------------------------------
cap = cv2.VideoCapture(0)

# optional fixed resolution for fair test
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# -----------------------------------
# Warmup (important for CUDA)
# -----------------------------------
print("Warming up model...")

for _ in range(20):
    ret, frame = cap.read()
    if ret:
        model(frame, verbose=False)

# -----------------------------------
# Benchmark
# -----------------------------------
num_frames = 100
total_time = 0

print("Benchmark started...")

for i in range(num_frames):

    ret, frame = cap.read()
    if not ret:
        break

    start = time.time()

    results = model(frame, verbose=False)

    end = time.time()

    frame_time = end - start
    total_time += frame_time

    img = results[0].plot()

    cv2.putText(
        img,
        f"Frame {i+1}/{num_frames}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,255,0),
        2
    )

    cv2.imshow("Benchmark Running", img)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# -----------------------------------
# Final Results
# -----------------------------------
avg_time = total_time / num_frames
avg_latency_ms = avg_time * 1000
avg_fps = 1 / avg_time

print("\n===== FINAL RESULT =====")
print(f"Average Latency : {avg_latency_ms:.2f} ms")
print(f"Average FPS     : {avg_fps:.2f}")

cap.release()
cv2.destroyAllWindows()