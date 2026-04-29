# file name: dataset_loader.py

import os
import torch
import torchvision
from PIL import Image
from torch.utils.data import Dataset


class BirdDroneDataset(Dataset):
    def __init__(self, root):
        self.img_dir = os.path.join(root, "images")
        self.label_dir = os.path.join(root, "labels")

        self.files = [
            f for f in os.listdir(self.img_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file = self.files[idx]

        img_path = os.path.join(self.img_dir, file)
        img = Image.open(img_path).convert("RGB")

        w, h = img.size

        label_file = os.path.join(
            self.label_dir,
            os.path.splitext(file)[0] + ".txt"
        )

        boxes = []
        labels = []

        if os.path.exists(label_file):
            with open(label_file, "r") as f:
                for line in f:
                    vals = line.strip().split()

                    if len(vals) == 5:
                        c, x, y, bw, bh = map(float, vals)

                        # Convert YOLO -> Pascal VOC
                        xmin = max(0, (x - bw / 2) * w)
                        ymin = max(0, (y - bh / 2) * h)
                        xmax = min(w, (x + bw / 2) * w)
                        ymax = min(h, (y + bh / 2) * h)

                        box_w = xmax - xmin
                        box_h = ymax - ymin

                        # Keep only valid boxes
                        if box_w > 2 and box_h > 2:
                            boxes.append([xmin, ymin, xmax, ymax])
                            labels.append(int(c) + 1)

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels
        }

        img = torchvision.transforms.functional.to_tensor(img)

        return img, target