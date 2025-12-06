import os
import csv
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm


# -----------------------------
# Data structures
# -----------------------------

@dataclass
class Detection:
    frame: int
    cx: float
    cy: float
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float


# -----------------------------
# 1. Run YOLO once: collect detections
# -----------------------------

def collect_detections(video_path: str, weights_path: str,
                       conf_thresh: float = 0.02,
                       roi: Optional[tuple] = None) -> List[List[Detection]]:
    """
    Run YOLO on each frame and collect all ball detections.

    Returns:
        all_dets: list of length T (num_frames), where all_dets[t] is a list of Detection.
    """
    model = YOLO(weights_path)
    model.to("cuda")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    all_dets: List[List[Detection]] = []

    pbar = tqdm(total=total_frames, desc="Collecting YOLO detections")
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        H, W = frame.shape[:2]
        frame_dets: List[Detection] = []

        results = model.predict(
            source=frame,
            imgsz=960,
            conf=conf_thresh,
            verbose=False,
            device="cuda",
        )

        if len(results) > 0:
            r = results[0]
            if r.boxes is not None and len(r.boxes) > 0:
                for box in r.boxes:
                    cls = int(box.cls.item())
                    if cls != 0:
                        continue  # only class 0 (ball)

                    conf = float(box.conf.item())
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0

                    # optional pitch ROI
                    if roi is not None:
                        rx0, ry0, rx1, ry1 = roi
                        if not (rx0 <= cx <= rx1 and ry0 <= cy <= ry1):
                            continue

                    frame_dets.append(
                        Detection(
                            frame=frame_idx,
                            cx=cx,
                            cy=cy,
                            conf=conf,
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                        )
                    )

        all_dets.append(frame_dets)
        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    return all_dets


# -----------------------------
# 2. Internal DP on a slice, optionally anchored at first frame
# -----------------------------

def _link_best_path_slice(
    dets_list: List[List[Detection]],
    alpha_conf: float,
    lambda_dist: float,
    gamma_null: float,
    force_first_det_index: Optional[int] = None,
    max_jump_px: Optional[float] = None,
) -> List[Optional[int]]:
    """
    Viterbi-style DP on a *slice* of frames.

    If force_first_det_index is not None, the path MUST start at that detection.
    max_jump_px: if not None, disallow transitions with distance > max_jump_px.
    """
    T = len(dets_list)
    Ks = [len(d) for d in dets_list]

    scores = []
    parents = []

    # --- Initialization at t'=0 ---
    K0 = Ks[0]
    scores0 = np.full(K0 + 1, -1e9, dtype=np.float32)
    parents0 = np.full(K0 + 1, -1, dtype=np.int32)

    if force_first_det_index is None:
        # free start
        for j, det in enumerate(dets_list[0]):
            scores0[j] = alpha_conf * det.conf
            parents0[j] = -1
        null_idx_0 = K0
        scores0[null_idx_0] = -gamma_null
        parents0[null_idx_0] = -1
    else:
        # forced start at a specific detection
        for j, det in enumerate(dets_list[0]):
            emit = alpha_conf * det.conf
            if j == force_first_det_index:
                scores0[j] = emit
            else:
                scores0[j] = -1e9  # impossible
            parents0[j] = -1

        null_idx_0 = K0
        scores0[null_idx_0] = -1e9  # null impossible at t'=0
        parents0[null_idx_0] = -1

    scores.append(scores0)
    parents.append(parents0)

    # --- DP for t' >= 1 ---
    max_jump2 = None if max_jump_px is None else max_jump_px * max_jump_px

    for t in range(1, T):
        K_prev = Ks[t - 1]
        K_curr = Ks[t]

        scores_prev = scores[t - 1]
        scores_curr = np.full(K_curr + 1, -1e9, dtype=np.float32)
        parents_curr = np.full(K_curr + 1, -1, dtype=np.int32)

        dets_prev = dets_list[t - 1]
        dets_curr = dets_list[t]

        # 1) real detections j at time t
        for j, det_j in enumerate(dets_curr):
            emit = alpha_conf * det_j.conf

            best_score = -1e9
            best_parent = -1

            # from prev detection i
            for i, det_i in enumerate(dets_prev):
                dx = det_j.cx - det_i.cx
                dy = det_j.cy - det_i.cy
                dist2 = dx * dx + dy * dy
                # if dist2 < max_jump2:
                    # print(f"Frame {t}: allowing jump from det {i} to {j} with dist2={dist2:.1f}")

                # HARD GATE: disallow insane jumps
                if (max_jump2 is not None) and (dist2 > max_jump2):
                    continue  # can't transition from i -> j

                trans = -lambda_dist * dist2
                s = scores_prev[i] + trans + emit
                if s > best_score:
                    best_score = s
                    best_parent = i

            # from prev null (no distance cost)
            null_prev_idx = K_prev
            s_null = scores_prev[null_prev_idx] + emit
            if s_null > best_score:
                best_score = s_null
                best_parent = null_prev_idx

            scores_curr[j] = best_score
            parents_curr[j] = best_parent

        # 2) null at time t
        null_idx = K_curr
        best_score_null = -1e9
        best_parent_null = -1

        for i in range(K_prev + 1):
            s = scores_prev[i] - gamma_null  # penalty per invisible frame
            if s > best_score_null:
                best_score_null = s
                best_parent_null = i

        scores_curr[null_idx] = best_score_null
        parents_curr[null_idx] = best_parent_null

        scores.append(scores_curr)
        parents.append(parents_curr)

    # --- Backtrack ---
    best_idx_slice: List[Optional[int]] = [None] * T
    scores_T = scores[-1]
    state = int(np.argmax(scores_T))

    for t in reversed(range(T)):
        K_t = Ks[t]
        if state == K_t:
            best_idx_slice[t] = None
        else:
            best_idx_slice[t] = state

        parent = parents[t][state]
        state = parent if t > 0 else state

    return best_idx_slice


def link_best_path_anchored(
    all_dets: List[List[Detection]],
    alpha_conf: float = 5.0,
    lambda_dist: float = 0.001,
    gamma_null: float = 1.0,
    start_conf_thresh: float = 0.45,
    max_jump_px: float = 6.0,   # <- tune this based on your video resolution/FPS
) -> List[Optional[int]]:
    """
    Anchored version:
      - find earliest frame where some detection has conf >= start_conf_thresh
      - force the path to start at that detection
      - disallow frame-to-frame jumps larger than max_jump_px
      - before that frame, best_idx[t] = None
    """
    T = len(all_dets)

    # 1) Find anchor (earliest high-conf detection)
    start_frame = None
    start_det_idx = None

    for t, dets_t in enumerate(all_dets):
        for j, det in enumerate(dets_t):
            if det.conf >= start_conf_thresh:
                start_frame = t
                start_det_idx = j
                break
        if start_frame is not None:
            break

    # If no such detection, just do unanchored DP from 0
    if start_frame is None:
        print(
            f"WARNING: No detection with conf >= {start_conf_thresh}. "
            "Using unanchored DP from frame 0."
        )
        return _link_best_path_slice(
            all_dets,
            alpha_conf,
            lambda_dist,
            gamma_null,
            force_first_det_index=None,
            max_jump_px=max_jump_px,
        )

    print(
        f"Anchoring trajectory at frame {start_frame}, detection index {start_det_idx} "
        f"(conf={all_dets[start_frame][start_det_idx].conf:.3f})"
    )

    # 2) DP on slice [start_frame : T), anchored at that detection, with jump gating
    dets_slice = all_dets[start_frame:]
    best_slice = _link_best_path_slice(
        dets_slice,
        alpha_conf=alpha_conf,
        lambda_dist=lambda_dist,
        gamma_null=gamma_null,
        force_first_det_index=start_det_idx,
        max_jump_px=max_jump_px,
    )

    # 3) Map back to full frame indices
    best_idx_full: List[Optional[int]] = [None] * T
    for dt, idx in enumerate(best_slice):
        t = start_frame + dt
        best_idx_full[t] = idx

    return best_idx_full



# -----------------------------
# 3. Render final track + CSV
# -----------------------------

def render_track(video_path: str,
                 all_dets: List[List[Detection]],
                 best_idx: List[Optional[int]],
                 out_video_path: str,
                 out_csv_path: str):

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS)
    W            = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H            = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0:
        fps = 25.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    os.makedirs(os.path.dirname(out_video_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(out_csv_path) or ".", exist_ok=True)
    out_vid = cv2.VideoWriter(out_video_path, fourcc, fps, (W, H))

    csv_f = open(out_csv_path, "w", newline="")
    writer = csv.writer(csv_f)
    writer.writerow(["frame", "x", "y", "visible", "conf", "num_candidates"])

    # -----------------------------
    # Persistent trajectory state
    # -----------------------------
    all_segments: List[List[tuple[int, int]]] = []  # list of segments
    current_segment: List[tuple[int, int]] = []     # active segment
    last_point: Optional[tuple[int, int]] = None
    last_vis_frame: Optional[int] = None

    JUMP_THRESH = 220.0   # px
    GAP_THRESH  = 5       # frames

    pbar = tqdm(total=total_frames, desc="Rendering anchored best path")
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        vis = frame.copy()
        dets_t = all_dets[frame_idx]
        chosen_j = best_idx[frame_idx]

        # draw all candidates (BLUE)
        for det in dets_t:
            x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 1)
            cv2.circle(vis, (int(det.cx), int(det.cy)), 3, (255, 0, 0), -1)

        # chosen detection logic
        if chosen_j is not None and 0 <= chosen_j < len(dets_t):
            det = dets_t[chosen_j]
            cx, cy = int(det.cx), int(det.cy)

            visible = 1
            conf = det.conf
            x_out, y_out = cx, cy

            # decide whether this belongs to the current segment
            if last_point is None or last_vis_frame is None:
                # first visible point -> start first segment
                current_segment = [(cx, cy)]
                all_segments.append(current_segment)
            else:
                dt = frame_idx - last_vis_frame
                dx = cx - last_point[0]
                dy = cy - last_point[1]
                dist = (dx * dx + dy * dy) ** 0.5
                # print(f"Frame {frame_idx}: dist={dist:.1f}, dt={dt}")

                if dist > JUMP_THRESH or dt > GAP_THRESH:
                    # big jump / big gap -> start new segment
                    current_segment = [(cx, cy)]
                    all_segments.append(current_segment)
                else:
                    # continue current segment
                    current_segment.append((cx, cy))

            last_point = (cx, cy)
            last_vis_frame = frame_idx

        else:
            # no ball this frame
            visible = 0
            conf = 0.0
            x_out, y_out = -1, -1
            # NOTE: we keep last_point / last_vis_frame to check gaps later

        # draw all segments accumulated so far (GREEN)
        for segment in all_segments:
            for i in range(1, len(segment)):
                cv2.line(vis, segment[i - 1], segment[i], (0, 255, 0), 2)

        info = f"frame={frame_idx} cand={len(dets_t)} vis={visible} conf={conf:.2f}"
        cv2.putText(vis, info, (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        out_vid.write(vis)
        writer.writerow([frame_idx, x_out, y_out, visible, f"{conf:.4f}", len(dets_t)])

        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    out_vid.release()
    csv_f.close()
    print(f"Saved video: {out_video_path}")
    print(f"Saved CSV  : {out_csv_path}")



# -----------------------------
# Main
# -----------------------------

if __name__ == "__main__":
    for i in range(2, 16):
        video_path   = f"videos/{i}.mov"
        weights_path = "runs/detect/cricket_ball_match_ft4/weights/best.pt"

        out_video_path = f"results/match_{i:02d}_bestpath_anchored.mp4"
        out_csv_path   = f"annotations/match_{i:02d}_bestpath_anchored.csv"
        os.makedirs("results", exist_ok=True)
        os.makedirs("annotations", exist_ok=True)

        # 1. Collect all detections (low conf_thresh to not miss ball)
        all_dets = collect_detections(
            video_path=video_path,
            weights_path=weights_path,
            conf_thresh=0.08,
            roi=None,       # add pitch ROI later if you want
        )

        # 2. Link into best path, anchored when we first see conf >= 0.45
        best_idx = link_best_path_anchored(
            all_dets,
            alpha_conf=5.0,
            lambda_dist=0.01,
            gamma_null=1.0,
            start_conf_thresh=0.45,
        )

        # 3. Render
        render_track(
            video_path=video_path,
            all_dets=all_dets,
            best_idx=best_idx,
            out_video_path=out_video_path,
            out_csv_path=out_csv_path,
        )
