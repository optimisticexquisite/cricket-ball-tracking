import os
import csv
import cv2
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm


# ==========================
# Simple Kalman tracker: [x, y, vx, vy]
# ==========================

class BallKalmanTracker:
    def __init__(self, dt=1.0, process_var=50.0, meas_var=20.0):
        """
        Constant-velocity Kalman filter.

        State: [x, y, vx, vy]^T
        dt:        nominal time step (in frames)
        process_var: process noise scale
        meas_var:  measurement noise scale
        """
        self.dt = dt

        # State and covariance
        self.x = None
        self.P = None

        # Matrices
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1,  0],
            [0, 0, 0,  1],
        ], dtype=np.float32)

        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float32)

        # Process noise
        self.Q = process_var * np.eye(4, dtype=np.float32)
        # Measurement noise
        self.R = meas_var * np.eye(2, dtype=np.float32)
        # Identity
        self.I = np.eye(4, dtype=np.float32)

    def init(self, x0, y0):
        """Initialize at position (x0, y0) with zero velocity."""
        self.x = np.array([[x0], [y0], [0.0], [0.0]], dtype=np.float32)
        self.P = np.eye(4, dtype=np.float32) * 500.0  # big initial uncertainty

    def predict(self):
        """Predict next state."""
        if self.x is None:
            return None
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, z=None):
        """Update with measurement z = [x, y]. If z is None, do nothing."""
        if self.x is None or z is None:
            return
        z = np.array(z, dtype=np.float32).reshape(2, 1)

        # Innovation
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.P = (self.I - K @ self.H) @ self.P

    def get_xy(self):
        if self.x is None:
            return None
        return float(self.x[0, 0]), float(self.x[1, 0])


# ==========================
# Helper: pick best detection
# ==========================

def pick_best_detection(detections, pred_xy, max_dist):
    """
    detections: list of dicts with keys: x1, y1, x2, y2, cx, cy, conf
    pred_xy: (x_pred, y_pred) or None
    max_dist: gating radius in pixels

    Returns: selected detection dict or None
    """
    if not detections:
        return None

    # If no prediction yet, just pick highest conf
    if pred_xy is None:
        return max(detections, key=lambda d: d["conf"])

    x_pred, y_pred = pred_xy
    best = None
    best_d = 1e9

    for det in detections:
        cx, cy = det["cx"], det["cy"]
        d = np.hypot(cx - x_pred, cy - y_pred)
        if d < best_d:
            best_d = d
            best = det

    if best_d > max_dist:
        return None

    return best


# ==========================
# Main debug function
# ==========================

def process_video_yolo_kf_debug(
    video_path,
    weights_path,
    out_video_path,
    out_csv_path,
    conf_thresh=0.02,
    base_max_dist=120.0,
    roi=None  # optional (x0, y0, x1, y1)
):
    """
    Full debug version:
      - All YOLO ball candidates: BLUE boxes
      - Kalman predicted region: GREY translucent circle
      - Selected detection: RED box
      - Filtered position: GREEN dot + trajectory line
    """

    model = YOLO(weights_path)
    model.to("cuda")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: cannot open {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS)
    W            = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H            = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # if fps is zero, set default for writing
    if fps <= 0:
        fps = 25.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    os.makedirs(os.path.dirname(out_video_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(out_csv_path) or ".", exist_ok=True)
    out_vid = cv2.VideoWriter(out_video_path, fourcc, fps, (W, H))

    csv_f = open(out_csv_path, "w", newline="")
    writer = csv.writer(csv_f)
    writer.writerow(["frame", "x", "y", "visible", "conf", "num_candidates"])

    tracker = BallKalmanTracker(dt=1.0, process_var=50.0, meas_var=20.0)
    initialized = False
    missed_count = 0

    traj = []
    pbar = tqdm(total=total_frames, desc="YOLO+KF DEBUG")
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        vis = frame.copy()

        # -----------------
        # 1) YOLO detections
        # -----------------
        results = model.predict(
            source=frame,
            imgsz=960,
            conf=conf_thresh,
            verbose=False,
            device="cuda",
        )

        detections = []
        if len(results) > 0:
            r = results[0]
            if r.boxes is not None and len(r.boxes) > 0:
                for box in r.boxes:
                    cls = int(box.cls.item())
                    if cls != 0:
                        continue  # only ball class

                    conf = float(box.conf.item())
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0

                    # optional ROI
                    if roi is not None:
                        x0r, y0r, x1r, y1r = roi
                        if not (x0r <= cx <= x1r and y0r <= cy <= y1r):
                            continue

                    detections.append({
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "cx": cx,
                        "cy": cy,
                        "conf": conf,
                    })

        # Draw ALL candidates in BLUE
        for det in detections:
            x1, y1, x2, y2 = int(det["x1"]), int(det["y1"]), int(det["x2"]), int(det["y2"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 1)  # blue box
            cv2.circle(vis, (int(det["cx"]), int(det["cy"])), 3, (255, 0, 0), -1)  # blue center

        # -----------------
        # 2) Kalman predict
        # -----------------
        tracker.predict()
        state_xy = tracker.get_xy()
        pred_xy = state_xy  # (x_pred, y_pred) or None

        # -----------------
        # 3) Gating radius (no adaptive complexity yet, easier debug)
        # -----------------
        current_max_dist = base_max_dist

        # Draw Kalman predicted region as GREY translucent circle
        if pred_xy is not None:
            x_pred, y_pred = int(pred_xy[0]), int(pred_xy[1])
            overlay = vis.copy()
            cv2.circle(overlay, (x_pred, y_pred), int(current_max_dist), (128, 128, 128), -1)
            vis = cv2.addWeighted(overlay, 0.3, vis, 0.7, 0)

            # Mark predicted center in yellow
            cv2.circle(vis, (x_pred, y_pred), 4, (0, 255, 255), -1)

        # -----------------
        # 4) Data association
        # -----------------
        best_det = pick_best_detection(detections, pred_xy, max_dist=current_max_dist)

        if not initialized:
            if best_det is not None:
                tracker.init(best_det["cx"], best_det["cy"])
                initialized = True
                missed_count = 0
                used_x, used_y, used_conf = best_det["cx"], best_det["cy"], best_det["conf"]
                visible = 1
            else:
                used_x = used_y = -1
                used_conf = 0.0
                visible = 0
        else:
            if best_det is not None:
                tracker.update(z=[best_det["cx"], best_det["cy"]])
                missed_count = 0
                used_conf = best_det["conf"]
                visible = 1
            else:
                tracker.update(z=None)
                missed_count += 1
                used_conf = 0.0
                visible = 0

            sx, sy = tracker.get_xy()
            used_x, used_y = sx, sy

        # -----------------
        # 5) Draw selected detection & trajectory
        # -----------------
        if visible:
            # selected detection: RED box
            if best_det is not None:
                x1, y1 = int(best_det["x1"]), int(best_det["y1"])
                x2, y2 = int(best_det["x2"]), int(best_det["y2"])
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)

            # filtered position: GREEN dot
            cv2.circle(vis, (int(used_x), int(used_y)), 6, (0, 255, 0), -1)
            traj.append((int(used_x), int(used_y)))
        else:
            used_x, used_y = -1, -1

        # Draw trajectory line (GREEN)
        for i in range(1, len(traj)):
            cv2.line(vis, traj[i - 1], traj[i], (0, 255, 0), 2)

        # Debug text overlay
        info_text = f"frame={frame_idx} | cand={len(detections)} | vis={visible} | conf={used_conf:.2f} | missed={missed_count}"
        cv2.putText(vis, info_text, (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        out_vid.write(vis)

        # CSV: one row per frame
        writer.writerow([
            frame_idx,
            int(used_x),
            int(used_y),
            int(visible),
            f"{used_conf:.4f}",
            len(detections)
        ])

        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    out_vid.release()
    csv_f.close()

    print(f"Saved debug video: {out_video_path}")
    print(f"Saved CSV        : {out_csv_path}")


if __name__ == "__main__":
    video_path   = "videos/2.mov"
    weights_path = "runs/detect/cricket_ball_match_ft4/weights/best.pt"  # your FT weights

    out_video_path = "results/match_01_yolo_kf_debug.mp4"
    out_csv_path   = "annotations/match_01_yolo_kf_debug.csv"

    os.makedirs("results", exist_ok=True)
    os.makedirs("annotations", exist_ok=True)

    # For now, no ROI (we want to see everything)
    roi = None

    process_video_yolo_kf_debug(
        video_path=video_path,
        weights_path=weights_path,
        out_video_path=out_video_path,
        out_csv_path=out_csv_path,
        conf_thresh=0.02,
        base_max_dist=120.0,
        roi=roi,
    )
