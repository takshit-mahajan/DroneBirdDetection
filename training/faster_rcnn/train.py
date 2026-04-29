# file name: train.py

import torch
import pandas as pd
import torchvision
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from dataset_loader import BirdDroneDataset
from tqdm import tqdm


def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using Device:", device)

    # Fast + Stable Settings
    num_classes = 3
    epochs = 5
    batch_size = 4

    # Dataset
    train_data = BirdDroneDataset("../../dataset/train")

    def collate_fn(batch):
        return tuple(zip(*batch))

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0
    )

    # Faster Model
    model = fasterrcnn_mobilenet_v3_large_320_fpn(weights="DEFAULT")

    in_features = model.roi_heads.box_predictor.cls_score.in_features

    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features,
        num_classes
    )

    model.to(device)

    # Lower LR to avoid NaN
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.001,
        momentum=0.9,
        weight_decay=0.0005
    )

    history = []

    for epoch in range(epochs):

        model.train()
        total_loss = 0

        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")

        for images, targets in loop:

            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            # Skip NaN batch safety
            if torch.isnan(losses):
                continue

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            total_loss += losses.item()

            loop.set_postfix(loss=losses.item())

        avg_loss = total_loss / len(train_loader)

        print(f"Epoch {epoch+1} Loss: {avg_loss:.4f}")

        history.append({
            "epoch": epoch + 1,
            "loss": avg_loss
        })

    # Save
    torch.save(model.state_dict(), "faster_rcnn_best.pth")
    pd.DataFrame(history).to_csv("results.csv", index=False)

    print("Training Completed Successfully")


if __name__ == "__main__":
    main()