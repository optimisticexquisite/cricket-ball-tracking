import os
import glob
from typing import Tuple, List

import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from tqdm import tqdm


# ----------------------------
# 1. Model definition (same as pretraining)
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
        feat = self.backbone(x)  # (B, num_feats)
        ball_logit = self.ball_head(feat)  # (B, 1)
        offset = self.offset_head(feat)    # (B, 2)

        p_ball = torch.sigmoid(ball_logit).squeeze(1)  # (B,)
        return p_ball, offset


# ----------------------------
# 2. Load checkpoint
# ----------------------------

def load_model(ckpt_path: str, device: str = "cuda") -> Tuple[nn.Module, int]:
    """
    Loads BallPatchNet from a checkpoint.
    Returns: (model, patch_size)
    """
    ckpt = torch.load(ckpt_path, map_location=device)

    patch_size = ckpt.get("patch_size", 96)

    model = BallPatchNet(backbone_name="resnet18", pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    print(f"Loaded checkpoint from {ckpt_path} (epoch={ckpt.get('epoch', 'NA')}, patch_size={patch_size})")
    return model, patch_size


# ----------------------------
# 3. Sliding-window detection on a single image
# ----------------------------

def build_inference_transform(patch_size: int):
    return transforms.Compose([
        transforms.Resize((patch_size, patch_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet mean
            std=[0.229, 0.224, 0.225],   # ImageNet std
        ),
    ])


def detect_ball_in_frame_sliding(
    img_bgr,
    model: nn.Module,
    device: str,
    patch_size: int = 96,
    stride: int = 32,
    batch_size: int = 256,
) -> Tuple[Tuple[int, int], float]:
    """
    Run a simple sliding-window over the frame and use BallPatchNet to find
    the most likely ball location.

    Returns:
        (cx_best, cy_best), p_best

    If something goes wrong, returns ((-1, -1), 0.0)
    """
    H, W, _ = img_bgr.shape
    transform = build_inference_transform(patch_size)

    centers: List[Tuple[float, float]] = []
    patches_tensor_list: List[torch.Tensor] = []

    # Collect all patches & their centers
    for y in range(0, max(H - patch_size, 1), stride):
        for x in range(0, max(W - patch_size, 1), stride):
            patch = img_bgr[y:y + patch_size, x:x + patch_size]
            if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
                continue

            patch_rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
            pil_patch = Image.fromarray(patch_rgb)
            t = transform(pil_patch)  # (3, patch_size, patch_size)
            patches_tensor_list.append(t)
            centers.append((x + patch_size / 2.0, y + patch_size / 2.0))

    if not patches_tensor_list:
        return (-1, -1), 0.0

    patches_tensor = torch.stack(patches_tensor_list)  # (N, 3, H, W)
    N = patches_tensor.size(0)

    best_p = 0.0
    best_center = (-1, -1)

    # Run in batches to avoid OOM
    with torch.no_grad():
        idx_start = 0
        while idx_start < N:
            idx_end = min(idx_start + batch_size, N)
            batch = patches_tensor[idx_start:idx_end].to(device)

            p_ball_batch, _ = model(batch)  # (B,)

            # Find best in this batch
            p_vals = p_ball_batch.cpu().numpy()
            for i, p in enumerate(p_vals):
                if p > best_p:
                    best_p = float(p)
                    center = centers[idx_start + i]
                    best_center = center

            idx_start = idx_end

    return (int(best_center[0]), int(best_center[1])), best_p


# ----------------------------
# 4. Process all picked frames and save overlays
# ----------------------------

def process_picked_frames(
    frames_root: str,
    output_root: str,
    ckpt_path: str,
    device: str = "cuda",
    patch_size_override: int = None,
    stride: int = 32,
):
    """
    frames_root: directory with subfolders 1,2,... containing picked frame JPGs
                 e.g. picked_frames/1/*.jpg, picked_frames/2/*.jpg
    output_root: where to save overlays
    ckpt_path:   path to BallPatchNet checkpoint
    """

    os.makedirs(output_root, exist_ok=True)

    model, patch_size_ckpt = load_model(ckpt_path, device=device)
    patch_size = patch_size_override if patch_size_override is not None else patch_size_ckpt

    # Find all JPG/PNG under picked_frames/*/
    subdirs = sorted(
        d for d in glob.glob(os.path.join(frames_root, "*"))
        if os.path.isdir(d)
    )

    print(f"Found subdirs: {subdirs}")

    for sub in subdirs:
        rel_name = os.path.basename(sub)
        out_subdir = os.path.join(output_root, rel_name)
        os.makedirs(out_subdir, exist_ok=True)

        img_paths = sorted(
            glob.glob(os.path.join(sub, "*.jpg"))
            + glob.glob(os.path.join(sub, "*.jpeg"))
            + glob.glob(os.path.join(sub, "*.png"))
        )

        print(f"\nProcessing {sub} ({len(img_paths)} images)")

        for img_path in tqdm(img_paths, desc=f"Subdir {rel_name}"):
            img = cv2.imread(img_path)
            if img is None:
                print(f"Warning: could not read {img_path}")
                continue

            (cx, cy), p_best = detect_ball_in_frame_sliding(
                img_bgr=img,
                model=model,
                device=device,
                patch_size=patch_size,
                stride=stride,
                batch_size=256,
            )

            # Draw prediction on a copy
            vis = img.copy()
            h, w, _ = vis.shape

            if p_best > 0:  # some prediction
                cv2.circle(vis, (cx, cy), 10, (0, 0, 255), 2)
                cv2.putText(
                    vis,
                    f"p={p_best:.2f}",
                    (cx + 10, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

                # Also save a zoomed crop around predicted center
                zoom_size = 96  # you can tweak this
                half = zoom_size // 2
                x0 = max(cx - half, 0)
                y0 = max(cy - half, 0)
                x1 = min(cx + half, w)
                y1 = min(cy + half, h)
                crop = img[y0:y1, x0:x1].copy()
            else:
                crop = None

            # Save overlay
            base = os.path.splitext(os.path.basename(img_path))[0]
            out_path = os.path.join(out_subdir, base + "_pred.jpg")
            cv2.imwrite(out_path, vis)

            # Save crop if available
            if crop is not None:
                crop_path = os.path.join(out_subdir, base + "_crop.jpg")
                cv2.imwrite(crop_path, crop)

        print(f"Saved overlays in {out_subdir}")


if __name__ == "__main__":
    # Adjust these paths to your server layout
    frames_root = "picked_frames"         # contains 1/, 2/, ...
    output_root = "picked_frames_vis"     # will be created
    ckpt_path = "checkpoints/ball_patch_pretrain_resnet18.pt"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    process_picked_frames(
        frames_root=frames_root,
        output_root=output_root,
        ckpt_path=ckpt_path,
        device=device,
        patch_size_override=None,  # or set explicitly (e.g. 96) if needed
        stride=32,                 # smaller stride = more precise but slower
    )
