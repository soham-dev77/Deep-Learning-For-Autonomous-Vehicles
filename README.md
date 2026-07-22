# Deep Learning for Autonomous Vehicles

A laptop-friendly autonomous-driving perception project built from scratch in Python/PyTorch. It trains independent modules on public real-world datasets and integrates them into one video pipeline:

`video frames -> lane segmentation -> object/pedestrian detection -> traffic sign recognition -> trajectory prediction -> decision logic -> annotated video + speaker alerts`

The project is designed for an RTX 4050 laptop GPU and does not require hardware, CARLA, AirSim, ROS, or any simulator.

## Highlights

- Lane detection with a custom U-Net semantic segmentation model trained on TuSimple lane labels.
- Traffic sign recognition with a custom CNN or ResNet classifier trained on GTSRB.
- Object and pedestrian detection through Ultralytics YOLOv8 or TorchVision Faster R-CNN, with COCO/KITTI adapters.
- Decision logic:
  - lane detected -> stay centered or steer back toward center
  - pedestrian/vehicle/obstacle detected -> sound alert
  - STOP sign detected -> STOP decision
- LSTM trajectory prediction from tracked object centers.
- Visualization overlays for lanes, boxes, sign actions, trajectories, and decision text.
- Modular folders: `data/`, `models/`, `training/`, `evaluation/`, `visualization/`, `pipeline/`, `decision/`.

## Quick Start (Windows + RTX 4050)

```powershell
git clone https://github.com/soham-dev77/Deep-Learning-For-Autonomous-Vehicles.git
cd Deep-Learning-For-Autonomous-Vehicles
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup.ps1
.\.venv\Scripts\Activate.ps1
python scripts\verify_environment.py
```

`setup.ps1` creates an isolated `.venv`, installs the verified CUDA 12.4 PyTorch/TorchVision build, and checks that the RTX GPU and TorchVision CUDA operations work. Do not install this project into a global Python environment that also contains TensorFlow or unrelated packages.

To repair a TorchVision CPU/CUDA mismatch inside the active project environment:

```powershell
pip uninstall -y torch torchvision torchaudio
pip install -r requirements-cuda124.txt
python scripts\verify_environment.py
```

## Dataset Layout

Run:

```powershell
python -m data.download_instructions
```

Expected folders:

```text
data/raw/tusimple/
  clips/
  label_data_0313.json
  label_data_0531.json
  label_data_0601.json

data/raw/gtsrb/
  Train.csv
  Train/<class_id>/*.png

data/raw/coco/
  train2017/
  val2017/
  annotations/instances_train2017.json
  annotations/instances_val2017.json

data/raw/kitti/
  training/image_2/*.png
  training/label_2/*.txt
```

Primary references used for the format contracts:

- [TuSimple lane detection label format](https://github.com/TuSimple/tusimple-benchmark/blob/master/doc/lane_detection/readme.md)
- [GTSRB official benchmark page](https://benchmark.ini.rub.de/)
- [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/)
- [TorchVision KITTI dataset docs](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.Kitti.html)
- [COCO official dataset](https://cocodataset.org/)
- [TorchVision CocoDetection docs](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.CocoDetection.html)
- [Ultralytics Python usage docs](https://docs.ultralytics.com/usage/python/)
- [TorchVision Faster R-CNN docs](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html)

## Train Modules

Download and place the datasets first. Their official sources and exact local layouts are documented in [docs/DATASETS.md](docs/DATASETS.md); the project intentionally does not automate license-gated dataset downloads.

Lane U-Net:

```powershell
python -m training.train_lane_unet --config configs/default.yaml --epochs 30 --batch-size 8
```

Traffic sign classifier:

```powershell
python -m training.train_sign_classifier --architecture resnet18 --epochs 20 --batch-size 64
```

YOLO detector on COCO:

```powershell
python -m training.train_detector --backend yolo --yolo-data coco.yaml --epochs 20 --batch-size 8
```

Faster R-CNN on the included COCO/KITTI adapters:

```powershell
python -m training.train_detector --backend fasterrcnn --dataset coco --epochs 10 --batch-size 4
python -m training.train_detector --backend fasterrcnn --dataset kitti --epochs 10 --batch-size 4
```

Trajectory LSTM:

```powershell
python scripts/export_tracks_from_video.py --input path\to\driving_video.mp4 --output data/processed/trajectories.csv
python -m training.train_trajectory --csv data/processed/trajectories.csv --epochs 30
```

## Run the Integrated Pipeline

For a verified no-dataset demo:

```powershell
python scripts\create_smoke_video.py
python app.py --input outputs\videos\smoke_input.mp4 --output outputs\videos\annotated_demo.mp4 --no-audio
```

For a real driving video after you have trained checkpoints:

```powershell
python app.py --input path\to\driving_video.mp4 --output outputs\videos\annotated_drive.mp4
```

Disable speaker alerts:

```powershell
python app.py --input path\to\driving_video.mp4 --no-audio
```

The pipeline can run before every checkpoint is trained:

- YOLOv8 can use pretrained `yolov8n.pt`.
- Lane detection uses the trained U-Net checkpoint when available and an OpenCV fallback only for demos.
- Traffic sign recognition only emits sign decisions after the GTSRB classifier checkpoint exists.
- Trajectory prediction uses the LSTM checkpoint when available and constant-velocity fallback otherwise.

## Run the Frontend

Start the local dashboard:

```powershell
python scripts/start_frontend.py --host 127.0.0.1 --port 7860
```

Open:

```text
http://127.0.0.1:7860
```

The dashboard provides:

- GPU/Torch/TorchVision CUDA status checks.
- Model checkpoint and dataset readiness indicators.
- One-click sample-video pipeline run.
- Upload-your-own-video testing.
- YOLOv8 or Faster R-CNN detector selection.
- Live job logs and output video preview.

More details: `docs/FRONTEND.md`.

## Smoke Test

This verifies model shapes, decision logic, and overlay rendering without downloading datasets:

```powershell
python scripts\smoke_test.py
python -m pytest -q
```

It writes `outputs/frames/smoke_test.jpg`.

## RTX 4050 Tips

- `configs/default.yaml` sets `project.device: cuda` and `project.require_gpu: true`, so scripts fail loudly instead of silently falling back to CPU.
- Start with `batch_size: 8` for U-Net and sign classification.
- Use `batch_size: 4` or lower for Faster R-CNN. Faster R-CNN also needs TorchVision CUDA custom ops; if your installed TorchVision shows `+cpu`, use YOLO or reinstall matching CUDA Torch/TorchVision builds.
- YOLOv8 fine-tuning usually fits with `imgsz=640`, `batch=8`; reduce to `batch=4` if VRAM is tight.
- Keep `project.mixed_precision: true` in `configs/default.yaml`.

## Resume Result Targets

After training, fill in `docs/RESULTS_TEMPLATE.md` with your actual metrics. Strong resume bullets could be:

- Built a modular PyTorch autonomous-driving perception stack integrating U-Net lane segmentation, YOLOv8/Faster R-CNN object detection, GTSRB traffic-sign recognition, and LSTM trajectory prediction.
- Trained and evaluated modules on TuSimple, COCO/KITTI, and GTSRB public datasets; deployed an end-to-end video pipeline with annotated overlays and real-time laptop audio alerts.
- Designed dataset adapters, checkpointed training scripts, decision logic, and tracking-based trajectory forecasting for reproducible local experimentation on an RTX 4050 laptop.

## Project Structure

```text
configs/          YAML configuration
data/             dataset adapters and local raw/processed dataset folders
models/           U-Net, traffic sign CNN/ResNet, detector wrappers, LSTM
training/         train scripts for each module
evaluation/       metrics and eval scripts
decision/         lane-centering, obstacle/sign decision logic
pipeline/         integrated video runtime and tracker
visualization/    overlays and sound alerts
frontend/         local FastAPI dashboard for testing videos
scripts/          smoke test, track export, KITTI-to-YOLO tools
tests/            no-dataset unit tests
outputs/          checkpoints, videos, frames
```

## Safety Note

This is an educational laptop project for perception and decision-logic learning. It is not vehicle-control software and must not be used to control a real car.
