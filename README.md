# Cricket Ball Tracking Pipeline

End-to-end workflow for detecting a cricket ball, fine-tuning YOLO models on match footage, and extracting a smooth anchored trajectory for downstream analytics.

## Repository Layout
- `code/` – main scripts, YAML configs (`cricket_ball.yaml`, `match_ball.yaml`), pretrained weights, and helper utilities.
- `videos/`, `results/`, `annotations/` – raw inputs, rendered overlays, and CSV exports.
- `cricket_ball_data/`, `match_data/` – expected dataset roots following the YOLO folder convention.

## Prerequisites
- Python 3.10+ and a CUDA-capable GPU (the scripts default to multi-GPU where available).
- NVIDIA drivers and CUDA/cuDNN that match your local PyTorch build.
- Kaggle credentials configured for [`kagglehub`](https://github.com/Kaggle/kagglehub) (place `kaggle.json` under `~/.kaggle` or set `KAGGLE_USERNAME` / `KAGGLE_KEY`).
- FFmpeg/OpenCV video codecs available on the host OS.

## Environment Setup
```bash
cd /home/rchethan1/cricket_ball
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
# Install the right Torch build for your CUDA version if pip wheels differ:
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## Pipeline — Primary Scripts
All commands assume you run them from `/home/rchethan1/cricket_ball/code`.

### 1. Download the Kaggle dataset – `download_data.py`
```bash
cd code
python download_data.py
```
The script pulls the `kushagra3204/cricket-ball-dataset-for-yolo` archive via Kaggle Hub and prints the cache path. Copy or symlink the `images/` and `labels/` folders into `code/cricket_ball_data/{train,valid,test}`. Update `cricket_ball.yaml` if you relocate the data.

### 2. Train a base YOLO detector – `train_yolo_cricket.py`
```bash
python train_yolo_cricket.py
```
Key knobs live in the script:
- `YOLO("yolov8l.pt")` defines the starting checkpoint (switch to `yolov8s.pt` for faster iterations).
- Training config reads `cricket_ball.yaml`, so ensure `path`, `train`, `val`, and `test` are valid.
- `device=[0,1,2,3]` uses data parallelism; set to a single index (e.g., `device=0`) if you only have one GPU.
Outputs land under `code/runs/detect/cricket_ball_yolov8l/weights/`.

### 3. Fine-tune on match footage – `ft_after_kaggle.py`
```bash
python ft_after_kaggle.py
```
Before running:
- Point `model = YOLO("runs/detect/cricket_ball_yolov8l2/weights/best.pt")` at the checkpoint you want to refine.
- Populate `match_data/images` (or split into `train/` + `val/`) and keep `match_ball.yaml` in sync.
- Adjust `device=[...]`, `imgsz`, `epochs`, and `lr0` to match your hardware budget.
Fine-tuned weights are saved in `runs/detect/cricket_ball_match_ft/`.

### 4. Build anchored trajectories – `yolo_bestpath.py`
```bash
python yolo_bestpath.py
```
What it does:
1. `collect_detections` runs low-threshold YOLO inference (`conf_thresh=0.08`) for every frame under `videos/{i}.mov`.
2. `link_best_path_anchored` performs a Viterbi-style DP with distance gating to recover a single coherent ball track, anchored at the first high-confidence detection.
3. `render_track` writes an overlayed MP4 (`results/match_##_bestpath_anchored.mp4`) plus a CSV (`annotations/match_##_bestpath_anchored.csv`) containing frame-wise positions, confidence, and candidate counts.

Tune `range(2, 16)`, `weights_path`, ROI settings, and motion penalties (`alpha_conf`, `lambda_dist`, `max_jump_px`) to suit each batch of matches.

## Configuration & Data Notes
- YAML files define dataset roots—never hard-code paths inside scripts. Update `cricket_ball.yaml` or `match_ball.yaml` if you stage data elsewhere.
- Place raw videos under `code/videos/` (mov/mp4). The helper scripts expect numeric filenames (`2.mov`, `12.mov`, …) but you can point to any path.
- `results/` and `annotations/` are created automatically. Clean them between experiments if disk space is limited.

## Legacy Utilities (reference only)
- `annotate_video.py` – mouse-driven frame extractor that writes YOLO-format labels for manual annotation.
- `frame_picker.py` – lightweight key-driven frame sampler that saves still images every *n* frames.
- `train_ball_patch_pretrain.py` – ResNet18 patch-classifier pretraining pipeline for ball vs. background patches.
- `demo_ball_patch_on_frames.py` – sliding-window visualizer that overlays `BallPatchNet` predictions on picked frames.
- `infer_video_motion_proposals.py` – motion-compensated patch proposals + `BallPatchNet` scoring to detect the ball without YOLO.
- `infer_yolo_on_video.py` – direct YOLO inference with per-frame CSV logging and trajectory rendering (no DP).
- `infer_yolo_sanity_check.py` – single-command YOLO sanity check that saves annotated videos for quick QA.
- `yolo_kalman.py` – integrates YOLO detections with a constant-velocity Kalman filter for smoother trajectories.
- `train_ball_patch_pretrain.py`, `infer_video_motion_proposals.py`, and `demo_ball_patch_on_frames.py` share the same `BallPatchNet` definition and checkpoints (stored under `code/checkpoints/`).

These scripts are kept for experimentation and debugging; they are not part of the primary production pipeline above.

## Troubleshooting
- If `kagglehub` cannot authenticate, verify `~/.kaggle/kaggle.json` permissions (`chmod 600`) and rerun `python download_data.py`.
- For CUDA runtime errors, confirm `nvidia-smi` works and that your Torch build matches the installed driver/CUDA toolkit.
- OpenCV video IO issues usually mean the codec is missing—install `ffmpeg` or switch to MP4/H.264 inputs.


Thanks to my senior Chethan Reddy for letting me use his GPU cluster!

