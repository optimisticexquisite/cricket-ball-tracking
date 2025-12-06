import os
import glob
import random
from typing import List, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from tqdm import tqdm


# ----------------------------
# 1. Dataset: YOLO → patch dataset
# ----------------------------

class YoloCricketPatchDataset(Dataset):
    """
    Builds a patch-level dataset from YOLO-format cricket ball labels.

    Each sample is a patch:
        - input: RGB patch (for now, no motion channel in this pretrain stage)
        - target: y_ball (0/1), dx, dy (offset from patch center; here ~0 for positives)
    """

    def __init__(
        self,
        root_dir: str,
        patch_size: int = 96,
        num_negative_per_image: int = 3,
        transform=None,
    ):
        """
        root_dir: path/to/{train,valid,test} (each contains images/ and labels/)
        """
        self.root_dir = root_dir
        self.img_dir = os.path.join(root_dir, "images")
        self.lbl_dir = os.path.join(root_dir, "labels")
        self.patch_size = patch_size
        self.num_negative_per_image = num_negative_per_image
        self.transform = transform

        self.samples: List[Tuple[str, float, float, int]] = []
        # Each element: (img_path, cx, cy, y_ball)
        # For pretrain: dx,dy will be assumed 0 for positives, ignored for negatives

        self._build_index()

    def _build_index(self):
        img_paths = sorted(
            glob.glob(os.path.join(self.img_dir, "*.jpg"))
            + glob.glob(os.path.join(self.img_dir, "*.png"))
            + glob.glob(os.path.join(self.img_dir, "*.jpeg"))
        )

        for img_path in img_paths:
            base = os.path.splitext(os.path.basename(img_path))[0]
            lbl_path = os.path.join(self.lbl_dir, base + ".txt")
            if not os.path.exists(lbl_path):
                continue

            with open(lbl_path, "r") as f:
                lines = f.read().strip().splitlines()

            if len(lines) == 0:
                continue

            # Load image once to get dimensions
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                W, H = im.size

            # Parse YOLO labels (might be multiple balls, but usually 1)
            ball_centers = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                class_id, x_c, y_c, w, h = parts
                class_id = int(class_id)
                # If you had multiple classes, you could filter here (e.g., only class_id == 0)
                x_c = float(x_c) * W
                y_c = float(y_c) * H
                bw = float(w) * W
                bh = float(h) * H

                ball_centers.append((x_c, y_c, bw, bh))

            if len(ball_centers) == 0:
                continue

            # Positive samples: one per ball bbox
            for (cx, cy, bw, bh) in ball_centers:
                self.samples.append((img_path, cx, cy, 1))

            # Negative samples: random patches away from any ball
            for _ in range(self.num_negative_per_image):
                # Try a few times to sample a patch center far enough from the ball(s)
                for _attempt in range(10):
                    cx_neg = random.uniform(0, W)
                    cy_neg = random.uniform(0, H)

                    ok = True
                    for (cx_b, cy_b, bw_b, bh_b) in ball_centers:
                        # Distance threshold or bbox overlap threshold
                        dx = cx_neg - cx_b
                        dy = cy_neg - cy_b
                        dist = (dx * dx + dy * dy) ** 0.5
                        # Ensure we are not too close to any ball
                        if dist < max(bw_b, bh_b) * 1.5:
                            ok = False
                            break
                    if ok:
                        self.samples.append((img_path, cx_neg, cy_neg, 0))
                        break  # move to next negative sample

        print(f"[Dataset] {self.root_dir} → total patches indexed: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, cx, cy, y_ball = self.samples[idx]

        with Image.open(img_path) as im:
            im = im.convert("RGB")
            W, H = im.size

            # Define patch
            ps = self.patch_size
            half = ps // 2

            # Make sure center is in bounds
            cx_clamped = np.clip(cx, half, W - half)
            cy_clamped = np.clip(cy, half, H - half)

            left = int(cx_clamped - half)
            upper = int(cy_clamped - half)
            right = left + ps
            lower = upper + ps

            patch = im.crop((left, upper, right, lower))

        if self.transform is not None:
            patch = self.transform(patch)  # shape: (3, H, W)

        # For this pretraining stage:
        # - Positives: ball roughly at center, so dx_gt = dy_gt = 0
        # - Negatives: dx, dy unused (we'll mask loss later)
        y_ball = float(y_ball)
        dx_gt = 0.0
        dy_gt = 0.0

        target = {
            "y_ball": torch.tensor(y_ball, dtype=torch.float32),
            "offset": torch.tensor([dx_gt, dy_gt], dtype=torch.float32),
        }

        return patch, target


# ----------------------------
# 2. Model: BallPatchNet with pretrained backbone
# ----------------------------

class BallPatchNet(nn.Module):
    def __init__(self, backbone_name: str = "resnet18", pretrained: bool = True):
        super().__init__()

        if backbone_name == "resnet18":
            backbone = models.resnet18(
                weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            )
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        # Replace final FC with identity to get a feature vector
        num_feats = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.ball_head = nn.Linear(num_feats, 1)
        self.offset_head = nn.Linear(num_feats, 2)

    def forward(self, x):
        # x: (B, 3, H, W)
        feat = self.backbone(x)  # (B, num_feats)
        ball_logit = self.ball_head(feat)  # (B, 1)
        offset = self.offset_head(feat)    # (B, 2)

        p_ball = torch.sigmoid(ball_logit).squeeze(1)  # (B,)
        return p_ball, offset


# ----------------------------
# 3. Training loop
# ----------------------------

def train(
    train_root: str,
    val_root: str,
    patch_size: int = 96,
    batch_size: int = 64,
    num_epochs: int = 20,
    lr: float = 1e-3,
    weight_offset: float = 0.1,
    num_workers: int = 4,
    device: str = "cuda",
):
    # Transforms (ImageNet-style normalization)
    transform = transforms.Compose([
        transforms.Resize((patch_size, patch_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
        transforms.RandomApply([transforms.GaussianBlur(3)], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet mean
            std=[0.229, 0.224, 0.225],   # ImageNet std
        )
    ])

    # Build explicit train / val datasets from respective folders
    train_ds = YoloCricketPatchDataset(
        root_dir=train_root,
        patch_size=patch_size,
        num_negative_per_image=3,
        transform=transform,
    )

    val_ds = YoloCricketPatchDataset(
        root_dir=val_root,
        patch_size=patch_size,
        num_negative_per_image=3,
        transform=transform,
    )

    print(f"[Split] train patches: {len(train_ds)}, val patches: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    # Model
    model = BallPatchNet(backbone_name="resnet18", pretrained=True)
    model.to(device)

    # Optim & loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    bce = nn.BCELoss()
    mse = nn.MSELoss()

    best_val_loss = float("inf")
    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = os.path.join("checkpoints", "ball_patch_pretrain_resnet18.pt")

    for epoch in range(1, num_epochs + 1):
        # --------- Train ---------
        model.train()
        train_loss = 0.0
        train_cls_correct = 0
        train_cls_total = 0

        for patches, target in tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs} [train]"):
            patches = patches.to(device)
            y_ball = target["y_ball"].to(device)      # (B,)
            offset_gt = target["offset"].to(device)   # (B,2)

            optimizer.zero_grad()
            p_ball, offset_pred = model(patches)      # p_ball: (B,), offset_pred: (B,2)

            # Classification loss
            loss_ball = bce(p_ball, y_ball)

            # Offset loss only for positives
            pos_mask = (y_ball > 0.5).float().unsqueeze(1)  # (B,1)
            if pos_mask.sum() > 0:
                loss_offset = mse(offset_pred * pos_mask, offset_gt * pos_mask)
            else:
                loss_offset = torch.tensor(0.0, device=device)

            loss = loss_ball + weight_offset * loss_offset
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * patches.size(0)

            # Train classification accuracy
            preds_cls = (p_ball >= 0.5).float()
            train_cls_correct += (preds_cls == y_ball).sum().item()
            train_cls_total += y_ball.numel()

        train_loss /= len(train_ds)
        train_acc = train_cls_correct / train_cls_total if train_cls_total > 0 else 0.0

        # --------- Validation ---------
        model.eval()
        val_loss = 0.0
        val_cls_correct = 0
        val_cls_total = 0

        with torch.no_grad():
            for patches, target in tqdm(val_loader, desc=f"Epoch {epoch}/{num_epochs} [val]"):
                patches = patches.to(device)
                y_ball = target["y_ball"].to(device)
                offset_gt = target["offset"].to(device)

                p_ball, offset_pred = model(patches)

                loss_ball = bce(p_ball, y_ball)
                pos_mask = (y_ball > 0.5).float().unsqueeze(1)
                if pos_mask.sum() > 0:
                    loss_offset = mse(offset_pred * pos_mask, offset_gt * pos_mask)
                else:
                    loss_offset = torch.tensor(0.0, device=device)

                loss = loss_ball + weight_offset * loss_offset
                val_loss += loss.item() * patches.size(0)

                # Val classification accuracy
                preds_cls = (p_ball >= 0.5).float()
                val_cls_correct += (preds_cls == y_ball).sum().item()
                val_cls_total += y_ball.numel()

        val_loss /= len(val_ds)
        val_acc = val_cls_correct / val_cls_total if val_cls_total > 0 else 0.0

        print(f"\n[Epoch {epoch}]")
        print(f"  Train: loss={train_loss:.4f}, acc={train_acc:.4f}")
        print(f"  Valid: loss={val_loss:.4f}, acc={val_acc:.4f}")

        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "train_acc": train_acc,
                    "val_acc": val_acc,
                    "patch_size": patch_size,
                },
                ckpt_path,
            )
            print(f"  -> Saved new best checkpoint to {ckpt_path}")


if __name__ == "__main__":
    # Example:
    # cricket_ball_data/
    #   train/
    #     images/
    #     labels/
    #   valid/
    #     images/
    #     labels/
    #   test/
    #     images/
    #     labels/

    base = "cricket_ball_data"  # <- change to os.path.join(path, "cricket_ball_data") if using kagglehub `path`
    train_root = os.path.join(base, "train")
    val_root = os.path.join(base, "valid")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train(
        train_root=train_root,
        val_root=val_root,
        patch_size=96,
        batch_size=128,
        num_epochs=20,
        lr=1e-3,
        weight_offset=0.1,
        num_workers=8,
        device=device,
    )
