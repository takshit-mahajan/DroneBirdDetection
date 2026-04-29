# file name: train.py

from ultralytics import YOLO

def main():
    model = YOLO("yolov8m.pt")   # Medium model for stronger accuracy benchmark

    model.train(
        data="../../dataset/data.yaml",
        epochs=30,
        imgsz=640,
        batch=4,              # Safe for RTX 4050 laptop
        workers=8,
        cache="disk",
        device=0,
        amp=True,
        project="../",
        name="yolov8m_train"
    )

if __name__ == "__main__":
    main()