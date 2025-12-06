from ultralytics import YOLO

def main():
    # Start from a pretrained YOLOv8s (you can also try 'yolov8m.pt')
    model = YOLO("yolov8l.pt")

    model.train(
        data="cricket_ball.yaml",
        imgsz=640,
        epochs=40,
        batch=32,
        device=[0,1,2,3],  # or just "0" if you want one GPU
        workers=8,
        name="cricket_ball_yolov8l"
    )

    # After training, best weights are in runs/detect/cricket_ball_yolov8s/weights/best.pt

if __name__ == "__main__":
    main()
