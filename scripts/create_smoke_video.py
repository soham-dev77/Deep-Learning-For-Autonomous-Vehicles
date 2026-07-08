from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from utils.io import ensure_dir


def main() -> None:
    output = Path("outputs/videos/smoke_input.mp4")
    ensure_dir(output.parent)
    width, height = 854, 480
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (width, height))
    for idx in range(120):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (45, 48, 50)
        cv2.rectangle(frame, (0, 260), (width, height), (55, 55, 55), -1)
        cv2.line(frame, (320, height), (410, 260), (255, 255, 255), 8)
        cv2.line(frame, (545, height), (450, 260), (255, 255, 255), 8)
        x = 500 + idx
        cv2.rectangle(frame, (x, 255), (x + 70, 390), (30, 30, 220), -1)
        cv2.circle(frame, (690, 180), 32, (0, 0, 255), -1)
        cv2.putText(frame, "STOP", (657, 188), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    print(f"wrote {output.resolve()}")


if __name__ == "__main__":
    main()
