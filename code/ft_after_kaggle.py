from ultralytics import YOLO

def main():
    # Start from your Kaggle ball model
    model = YOLO("runs/detect/cricket_ball_yolov8l2/weights/best.pt")  # <-- adjust path

    model.train(
        data="match_ball.yaml",
        imgsz=960,        # bigger helps tiny balls
        epochs=60,        # you can stop earlier if val stabilizes
        batch=16,
        lr0=1e-4,         # smaller LR for fine-tuning
        device=[1,2,3,4,5,6,7],       # or [0,1,2,3] if you actually want multi-GPU
        name="cricket_ball_match_ft", 
    )

if __name__ == "__main__":
    main()
