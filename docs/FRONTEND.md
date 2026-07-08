# Frontend Dashboard

The project includes a local FastAPI dashboard for testing the full autonomous-driving pipeline without memorizing CLI commands.

## Start

```powershell
cd Deep-Learning-For-Autonomous-Vehicles
python scripts/start_frontend.py --host 127.0.0.1 --port 7860
```

Then open:

```text
http://127.0.0.1:7860
```

## What It Tests

- CUDA availability and GPU name.
- PyTorch and TorchVision versions.
- TorchVision CUDA custom ops, required for Faster R-CNN.
- Checkpoint readiness for Lane U-Net, GTSRB ResNet, Faster R-CNN, and Trajectory LSTM.
- Dataset folder readiness for TuSimple, GTSRB, COCO, and KITTI.
- Full video pipeline execution through the same `app.py` entry point used by the CLI.

## Dashboard Workflow

1. Choose the detector: `YOLOv8` or `Faster R-CNN`.
2. Keep speaker alerts off while testing, or turn them on for the real alert behavior.
3. Click `Run Sample Video` for a no-dataset smoke demo.
4. Upload a driving video to run the same pipeline on your own footage.
5. Watch live logs and preview the generated annotated video.

Generated frontend outputs are written to:

```text
outputs/frontend/jobs/
```

These files are ignored by Git because they are generated artifacts.

## Notes

- The frontend intentionally runs one GPU job at a time to avoid VRAM contention on a laptop GPU.
- The backend calls `app.py`, so frontend and CLI behavior stay consistent.
- If the dashboard reports TorchVision CUDA ops as unavailable, reinstall matching CUDA PyTorch/TorchVision wheels before using Faster R-CNN.
