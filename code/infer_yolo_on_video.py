import os
import csv

import cv2
from ultralytics import YOLO
from tqdm import tqdm


def process_video_yolo(
    video_path: str,
    weights_path: str,
    out_video_path: str,
    out_csv_path: str,
    conf_thresh: float = 0.3,
):
    """
    Run YOLO on every frame:
      - pick highest-confidence 'ball' detection (class 0)
      - write centroid + visible flag
      - overlay box/center and trajectory
    """

    model = YOLO(weights_path)
    model.to("cuda")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: could not open {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(os.path.dirname(out_video_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(out_csv_path) or ".", exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_vid = cv2.VideoWriter(out_video_path, fourcc, fps, (W, H))

    csv_f = open(out_csv_path, "w", newline="")
    writer = csv.writer(csv_f)
    writer.writerow(["frame", "x", "y", "visible", "conf"])

    traj = []

    print(f"Processing {video_path} → {out_video_path}, {out_csv_path}")
    pbar = tqdm(total=total_frames)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run YOLO on this frame
        results = model.predict(
            source=frame,
            imgsz=640,
            conf=conf_thresh,
            verbose=False,
            device="cuda",
        )

        x_c, y_c = -1, -1
        best_conf = 0.0
        visible = 0

        if len(results) > 0:
            r = results[0]
            if r.boxes is not None and len(r.boxes) > 0:
                # filter class 0 (ball)
                for box in r.boxes:
                    cls = int(box.cls.item())
                    if cls != 0:
                        continue
                    conf = float(box.conf.item())
                    if conf > best_conf:
                        # xyxy
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        x_c = (x1 + x2) / 2.0
                        y_c = (y1 + y2) / 2.0
                        best_conf = conf

                if best_conf > 0:
                    visible = 1

        # Write CSV row
        writer.writerow([frame_idx, int(x_c), int(y_c), visible, f"{best_conf:.4f}"])

        # Overlay
        vis = frame.copy()
        if visible:
            cv2.circle(vis, (int(x_c), int(y_c)), 8, (0, 0, 255), 2)
            cv2.putText(
                vis,
                f"{best_conf:.2f}",
                (int(x_c) + 10, int(y_c) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            traj.append((int(x_c), int(y_c)))

        # Draw trajectory
        for i in range(1, len(traj)):
            cv2.line(vis, traj[i - 1], traj[i], (0, 255, 0), 2)

        out_vid.write(vis)

        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    out_vid.release()
    csv_f.close()
    print("Done.")


if __name__ == "__main__":
    video_path = "videos/2.mov"
    weights_path = "runs/detect/cricket_ball_yolov8s/weights/best.pt"

    out_video_path = "results/match_01_yolo_overlay.mp4"
    out_csv_path = "annotations/match_01_yolo_preds.csv"

    os.makedirs("results", exist_ok=True)
    os.makedirs("annotations", exist_ok=True)

    process_video_yolo(
        video_path=video_path,
        weights_path=weights_path,
        out_video_path=out_video_path,
        out_csv_path=out_csv_path,
        conf_thresh=0.1,
    )
