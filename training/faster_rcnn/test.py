# file name: test_image.py

import cv2
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Classes
# -----------------------------
classes = {
    1: "Bird",
    2: "Drone"
}

# -----------------------------
# Load Model
# -----------------------------
model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=None)

in_features = model.roi_heads.box_predictor.cls_score.in_features

model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
    in_features,
    3
)

model.load_state_dict(torch.load("faster_rcnn_best.pth"))
model.to(device)
model.eval()

# -----------------------------
# Load Image
# -----------------------------
frame = cv2.imread("drone.jpg")

img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
img = torchvision.transforms.functional.to_tensor(img).to(device)

# -----------------------------
# Prediction
# -----------------------------
with torch.no_grad():
    outputs = model([img])[0]

# PRINT RAW RESULTS
print("Labels :", outputs["labels"])
print("Scores :", outputs["scores"])
print("Boxes  :", outputs["boxes"])

# -----------------------------
# Draw Boxes (very low threshold)
# -----------------------------
for box, label, score in zip(
    outputs["boxes"],
    outputs["labels"],
    outputs["scores"]
):

    if score > 0.01:

        x1, y1, x2, y2 = map(int, box.cpu().numpy())

        name = classes.get(label.item(), "Unknown")

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

        cv2.putText(
            frame,
            f"{name} {score:.2f}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,0),
            2
        )

# -----------------------------
# Show Result
# -----------------------------
cv2.imshow("Detection Result", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()