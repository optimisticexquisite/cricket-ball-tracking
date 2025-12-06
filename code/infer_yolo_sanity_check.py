from ultralytics import YOLO

model = YOLO("runs/detect/cricket_ball_match_ft4/weights/best.pt")

model.predict(
    source="videos/12.mov",   # or your .mov
    imgsz=640,
    conf=0.02,                      # lower it a lot for debugging
    save=True,                      # saves annotated video
    save_txt=False,
    device="cuda",
)
