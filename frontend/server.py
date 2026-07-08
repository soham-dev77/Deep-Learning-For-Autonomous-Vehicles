from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
import torchvision
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from utils.config import assert_torchvision_cuda_ops
from utils.io import ensure_dir


ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "frontend" / "static"
OUTPUTS_DIR = ROOT / "outputs"
FRONTEND_OUTPUTS = ensure_dir(OUTPUTS_DIR / "frontend")
UPLOADS_DIR = ensure_dir(FRONTEND_OUTPUTS / "uploads")
JOBS_DIR = ensure_dir(FRONTEND_OUTPUTS / "jobs")
LOG_LIMIT = 600

app = FastAPI(title="Deep Learning for Autonomous Driving Frontend")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")


class RunRequest(BaseModel):
    detector: Literal["yolo", "fasterrcnn"] = "yolo"
    audio: bool = False


@dataclass
class Job:
    id: str
    input_path: Path
    output_path: Path
    detector: str
    audio: bool
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    ended_at: float | None = None
    returncode: int | None = None
    logs: list[str] = field(default_factory=list)
    process: subprocess.Popen | None = None

    def snapshot(self) -> dict:
        output_url = None
        if self.output_path.exists():
            output_url = "/outputs/" + self.output_path.relative_to(OUTPUTS_DIR).as_posix()
        return {
            "id": self.id,
            "status": self.status,
            "detector": self.detector,
            "audio": self.audio,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "returncode": self.returncode,
            "input": str(self.input_path),
            "output": str(self.output_path),
            "output_url": output_url,
            "logs": self.logs[-LOG_LIMIT:],
        }


jobs: dict[str, Job] = {}
jobs_lock = threading.Lock()
gpu_lock = threading.Lock()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status() -> dict:
    cuda_ok = torch.cuda.is_available()
    torchvision_ops_ok = False
    torchvision_error = None
    if cuda_ok:
        try:
            assert_torchvision_cuda_ops()
            torchvision_ops_ok = True
        except Exception as exc:
            torchvision_error = str(exc)

    return {
        "hardware": {
            "cuda": cuda_ok,
            "gpu": torch.cuda.get_device_name(0) if cuda_ok else "Unavailable",
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "torchvision_cuda_ops": torchvision_ops_ok,
            "torchvision_error": torchvision_error,
        },
        "models": _model_status(),
        "datasets": _dataset_status(),
        "artifacts": _recent_artifacts(),
    }


@app.post("/api/jobs/sample")
def run_sample(request: RunRequest) -> dict:
    sample_video = OUTPUTS_DIR / "videos" / "smoke_input.mp4"
    if not sample_video.exists():
        _run_blocking([sys.executable, str(ROOT / "scripts" / "create_smoke_video.py")])
    return _create_job(sample_video, request.detector, request.audio).snapshot()


@app.post("/api/jobs/upload")
async def upload_and_run(
    detector: Literal["yolo", "fasterrcnn"] = Form("yolo"),
    audio: bool = Form(False),
    file: UploadFile = File(...),
) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing file name.")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise HTTPException(status_code=400, detail="Upload a video file.")
    job_id = uuid.uuid4().hex[:10]
    input_path = UPLOADS_DIR / f"{job_id}{suffix}"
    with input_path.open("wb") as handle:
        while chunk := await file.read(1024 * 1024):
            handle.write(chunk)
    return _create_job(input_path, detector, audio, job_id=job_id).snapshot()


@app.get("/api/jobs")
def list_jobs() -> dict:
    with jobs_lock:
        snapshots = [job.snapshot() for job in sorted(jobs.values(), key=lambda item: item.created_at)]
    return {"jobs": snapshots}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = _get_job(job_id)
    return job.snapshot()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    job = _get_job(job_id)
    if job.status not in {"queued", "running"}:
        return job.snapshot()
    job.status = "cancelled"
    job.ended_at = time.time()
    if job.process and job.process.poll() is None:
        job.process.terminate()
    job.logs.append("Job cancelled.")
    return job.snapshot()


def _create_job(
    input_path: Path,
    detector: str,
    audio: bool,
    job_id: str | None = None,
) -> Job:
    job_id = job_id or uuid.uuid4().hex[:10]
    output_path = JOBS_DIR / f"{job_id}_{detector}.mp4"
    job = Job(job_id, input_path.resolve(), output_path.resolve(), detector, audio)
    with jobs_lock:
        jobs[job_id] = job
    thread = threading.Thread(target=_run_job, args=(job,), daemon=True)
    thread.start()
    return job


def _run_job(job: Job) -> None:
    with gpu_lock:
        if job.status == "cancelled":
            return
        job.status = "running"
        job.started_at = time.time()
        command = [
            sys.executable,
            str(ROOT / "app.py"),
            "--input",
            str(job.input_path),
            "--output",
            str(job.output_path),
            "--detector",
            job.detector,
        ]
        if not job.audio:
            command.append("--no-audio")
        job.logs.append("$ " + " ".join(_quote(part) for part in command))
        try:
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            process = subprocess.Popen(
                command,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                creationflags=creationflags,
            )
            job.process = process
            assert process.stdout is not None
            for line in process.stdout:
                job.logs.append(line.rstrip())
                del job.logs[:-LOG_LIMIT]
            job.returncode = process.wait()
            job.ended_at = time.time()
            if job.status == "cancelled":
                return
            job.status = "complete" if job.returncode == 0 and job.output_path.exists() else "failed"
        except Exception as exc:
            job.status = "failed"
            job.ended_at = time.time()
            job.logs.append(f"Frontend job error: {exc}")


def _get_job(job_id: str) -> Job:
    with jobs_lock:
        job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


def _run_blocking(command: list[str]) -> None:
    subprocess.run(command, cwd=str(ROOT), check=True)


def _model_status() -> list[dict]:
    paths = {
        "Lane U-Net": ROOT / "outputs" / "checkpoints" / "lane_unet_best.pt",
        "GTSRB ResNet": ROOT / "outputs" / "checkpoints" / "gtsrb_resnet_best.pt",
        "Faster R-CNN": ROOT / "outputs" / "checkpoints" / "fasterrcnn_best.pt",
        "Trajectory LSTM": ROOT / "outputs" / "checkpoints" / "trajectory_lstm_best.pt",
        "YOLOv8": ROOT / "yolov8n.pt",
    }
    return [
        {
            "name": name,
            "ready": path.exists(),
            "path": str(path.relative_to(ROOT)),
            "size_mb": round(path.stat().st_size / 1_000_000, 2) if path.exists() else 0,
        }
        for name, path in paths.items()
    ]


def _dataset_status() -> list[dict]:
    checks = {
        "TuSimple": ROOT / "data" / "raw" / "tusimple",
        "GTSRB": ROOT / "data" / "raw" / "gtsrb",
        "COCO": ROOT / "data" / "raw" / "coco",
        "KITTI": ROOT / "data" / "raw" / "kitti",
    }
    return [
        {
            "name": name,
            "ready": path.exists() and any(path.iterdir()),
            "path": str(path.relative_to(ROOT)),
        }
        for name, path in checks.items()
    ]


def _recent_artifacts() -> list[dict]:
    videos = sorted((OUTPUTS_DIR / "videos").glob("*.mp4"), key=lambda path: path.stat().st_mtime)
    frontend_videos = sorted(JOBS_DIR.glob("*.mp4"), key=lambda path: path.stat().st_mtime)
    items = (videos + frontend_videos)[-8:]
    return [
        {
            "name": path.name,
            "url": "/outputs/" + path.relative_to(OUTPUTS_DIR).as_posix(),
            "size_mb": round(path.stat().st_size / 1_000_000, 2),
        }
        for path in reversed(items)
    ]


def _quote(value: str) -> str:
    return f'"{value}"' if " " in value else value


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the local frontend dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    uvicorn.run("frontend.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()

