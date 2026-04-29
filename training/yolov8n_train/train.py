# file name: train.py

from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")   # Best for high FPS deployment

    model.train(
        data="../../dataset/data.yaml",
        epochs=30,
        imgsz=640,          # Train quality
        batch=16,           # Safe for RTX 4050
        workers=8,
        cache="disk",
        device=0,
        amp=True,
        project="../",
        name="yolov8n_train"
    )

if __name__ == "__main__":
    main()