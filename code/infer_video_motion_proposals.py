import os
import csv
from typing import Tuple, List

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torchvision import models, transforms


# ----------------------------
# 1. Model (same as pretrain)
# ----------------------------

class BallPatchNet(nn.Module):
    def __init__(self, backbone_name: str = "resnet18", pretrained: bool = False):
        super().__init__()

        if backbone_name == "resnet18":
            backbone = models.resnet18(
                weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            )
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        num_feats = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.ball_head = nn.Linear(num_feats, 1)
        self.offset_head = nn.Linear(num_feats, 2)

    def forward(self, x):
        feat = self.backbone(x)            # (B, num_feats)
        ball_logit = self.ball_head(feat)  # (B, 1)
        offset = self.offset_head(feat)    # (B, 2)
        p_ball = torch.sigmoid(ball_logit).squeeze(1)  # (B,)
        return p_ball, offset


# ----------------------------
# 2. Load checkpoint
# ----------------------------

def load_model(ckpt_path: str, device: str = "cuda") -> Tuple[nn.Module, int]:
    ckpt = torch.load(ckpt_path, map_location=device)

    patch_size = ckpt.get("patch_size", 96)

    model = BallPatchNet(backbone_name="resnet18", pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    print(f"[load_model] Loaded {ckpt_path} (epoch={ckpt.get('epoch', 'NA')}, patch_size={patch_size})")
    return model, patch_size


def build_inference_transform(patch_size: int):
    return transforms.Compose([
        transforms.Resize((patch_size, patch_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
    ])


# ----------------------------
# 3. Motion-based proposals
# ----------------------------

def compute_motion_mask(prev_bgr, curr_bgr, motion_thresh: int = 25) -> np.ndarray:
    """
    Returns a binary motion mask (uint8, 0/255) between two frames.
    """
    prev_gray = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)

    diff = cv2.absdiff(curr_gray, prev_gray)
    diff_blur = cv2.GaussianBlur(diff, (5, 5), 0)

    _, motion_bin = cv2.threshold(diff_blur, motion_thresh, 255, cv2.THRESH_BINARY)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    motion_bin = cv2.morphologyEx(motion_bin, cv2.MORPH_OPEN, kernel, iterations=1)
    motion_bin = cv2.morphologyEx(motion_bin, cv2.MORPH_CLOSE, kernel, iterations=1)

    return motion_bin


def find_motion_blobs(motion_mask: np.ndarray,
                      area_min: int = 20,
                      area_max: int = 2000) -> List[Tuple[int, int, int, int]]:
    """
    Find bounding boxes of moving blobs in the motion mask.
    Returns list of (x, y, w, h).
    """
    contours, _ = cv2.findContours(motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if area < area_min or area > area_max:
            continue
        boxes.append((x, y, w, h))

    return boxes


# ----------------------------
# 4. Per-frame detection using motion proposals
# ----------------------------

def detect_ball_motion_proposals(
    frame_bgr,
    prev_bgr,
    model: nn.Module,
    device: str,
    patch_size: int,
    transform,
    motion_thresh: int = 25,
    area_min: int = 20,
    area_max: int = 2000,
    p_thresh: float = 0.5,
) -> Tuple[int, int, float, bool]:
    """
    Use motion between prev_bgr and frame_bgr to propose regions.
    Run BallPatchNet on each candidate patch, pick the best.

    Returns:
        (x_best, y_best, p_best, visible)
         where visible = True if p_best >= p_thresh and at least one candidate.
    """
    H, W, _ = frame_bgr.shape

    if prev_bgr is None:
        # No motion info on the first frame.
        return -1, -1, 0.0, False

    motion_mask = compute_motion_mask(prev_bgr, frame_bgr, motion_thresh=motion_thresh)
    boxes = find_motion_blobs(motion_mask, area_min=area_min, area_max=area_max)

    if len(boxes) == 0:
        return -1, -1, 0.0, False

    patches = []
    centers = []

    for (x, y, w, h) in boxes:
        cx = x + w / 2.0
        cy = y + h / 2.0

        # Define a square patch around the center
        ps = patch_size
        half = ps // 2
        x0 = int(max(cx - half, 0))
        y0 = int(max(cy - half, 0))
        x1 = int(min(cx + half, W))
        y1 = int(min(cy + half, H))

        # Ensure patch is correct size by padding if necessary
        patch = frame_bgr[y0:y1, x0:x1]
        if patch.shape[0] <= 0 or patch.shape[1] <= 0:
            continue

        # Resize to patch_size
        patch_resized = cv2.resize(patch, (patch_size, patch_size), interpolation=cv2.INTER_LINEAR)

        patch_rgb = cv2.cvtColor(patch_resized, cv2.COLOR_BGR2RGB)
        pil_patch = Image.fromarray(patch_rgb)
        t = transform(pil_patch)  # (3, H, W)

        patches.append(t)
        centers.append((cx, cy))

    if not patches:
        return -1, -1, 0.0, False

    patches_tensor = torch.stack(patches).to(device)  # (N, 3, H, W)

    with torch.no_grad():
        p_ball, _ = model(patches_tensor)  # (N,)

    p_vals = p_ball.cpu().numpy()

    # Find the best candidate
    idx_best = int(np.argmax(p_vals))
    p_best = float(p_vals[idx_best])
    cx_best, cy_best = centers[idx_best]

    visible = (p_best >= p_thresh)
    if not visible:
        return -1, -1, p_best, False

    return int(cx_best), int(cy_best), p_best, True


# ----------------------------
# 5. Run on a full video
# ----------------------------

def process_video_motion(
    video_path: str,
    ckpt_path: str,
    out_video_path: str,
    out_csv_path: str,
    device: str = "cuda",
    motion_thresh: int = 25,
    area_min: int = 20,
    area_max: int = 2000,
    p_thresh: float = 0.5,
):
    """
    Runs motion-aware detection on the entire video:
      - proposals from motion
      - classify patches with BallPatchNet
      - pick best per frame

    Saves:
      - processed MP4 with overlay
      - CSV: frame,x,y,visible
    """
    model, patch_size = load_model(ckpt_path, device=device)
    transform = build_inference_transform(patch_size)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[process_video_motion] ERROR: cannot open {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[process_video_motion] {video_path}: {total_frames} frames, {fps:.2f} fps, {width}x{height}")

    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    os.makedirs(os.path.dirname(out_video_path) or ".", exist_ok=True)
    out_vid = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))

    # CSV writer
    os.makedirs(os.path.dirname(out_csv_path) or ".", exist_ok=True)
    csv_file = open(out_csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["frame", "x", "y", "visible", "p_ball"])

    prev_frame = None
    traj_points: List[Tuple[int, int]] = []

    frame_idx = 0

    with torch.no_grad():
        pbar = tqdm(total=total_frames, desc="Processing frames")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            x_pred, y_pred, p_best, visible = detect_ball_motion_proposals(
                frame_bgr=frame,
                prev_bgr=prev_frame,
                model=model,
                device=device,
                patch_size=patch_size,
                transform=transform,
                motion_thresh=motion_thresh,
                area_min=area_min,
                area_max=area_max,
                p_thresh=p_thresh,
            )

            if visible:
                csv_writer.writerow([frame_idx, x_pred, y_pred, 1, f"{p_best:.4f}"])
                traj_points.append((x_pred, y_pred))
            else:
                csv_writer.writerow([frame_idx, -1, -1, 0, f"{p_best:.4f}"])

            # Draw overlay
            vis = frame.copy()
            if visible:
                cv2.circle(vis, (x_pred, y_pred), 10, (0, 0, 255), 2)
                cv2.putText(
                    vis,
                    f"p={p_best:.2f}",
                    (x_pred + 10, y_pred - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            # Draw trajectory so far
            for i in range(1, len(traj_points)):
                cv2.line(vis, traj_points[i-1], traj_points[i], (0, 255, 0), 2)

            out_vid.write(vis)

            prev_frame = frame.copy()
            frame_idx += 1
            pbar.update(1)

        pbar.close()

    cap.release()
    out_vid.release()
    csv_file.close()

    print(f"[process_video_motion] Saved overlay video to {out_video_path}")
    print(f"[process_video_motion] Saved CSV to {out_csv_path}")


if __name__ == "__main__":
    # Example usage on server:
    # Adjust these paths before running
    video_path = "videos/2.mov"  # or .mov
    ckpt_path = "checkpoints/ball_patch_pretrain_resnet18.pt"

    out_video_path = "results/match_02_motion_overlay.mp4"
    out_csv_path = "annotations/match_02_motion_preds.csv"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs("results", exist_ok=True)
    os.makedirs("annotations", exist_ok=True)

    process_video_motion(
        video_path=video_path,
        ckpt_path=ckpt_path,
        out_video_path=out_video_path,
        out_csv_path=out_csv_path,
        device=device,
        motion_thresh=25,   # tuneable
        area_min=30,        # tune depending on ball size in pixels
        area_max=2500,      # upper bound to avoid big blobs
        p_thresh=0.5,       # detection threshold
    )
