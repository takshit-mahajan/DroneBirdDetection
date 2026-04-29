# file name: train.py

from ultralytics import YOLO

def main():
    model = YOLO("yolov8s.pt")   # Better accuracy than v8n

    model.train(
        data="../../dataset/data.yaml",
        epochs=30,
        imgsz=640,
        batch=8,              # Safe for RTX 4050 laptop
        workers=8,
        cache="disk",
        device=0,
        amp=True,
        project="../",
        name="yolov8s_train"
    )

if __name__ == "__main__":
    main()