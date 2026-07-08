from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from utils.types import Detection


@dataclass
class TrackState:
    track_id: int
    label: str
    center: tuple[float, float]
    missed: int = 0
    history: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=32))


class CentroidTracker:
    """Lightweight centroid tracker for trajectory histories without external simulators."""

    def __init__(self, max_distance: float = 90.0, max_missed: int = 8, history_size: int = 32) -> None:
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.history_size = history_size
        self._next_id = 1
        self.tracks: dict[int, TrackState] = {}

    def update(self, detections: list[Detection]) -> list[Detection]:
        if not self.tracks:
            for detection in detections:
                self._create_track(detection)
            return detections

        unmatched_detections = set(range(len(detections)))
        unmatched_tracks = set(self.tracks.keys())
        if detections:
            track_ids = list(self.tracks)
            track_centers = np.array([self.tracks[tid].center for tid in track_ids], dtype=np.float32)
            det_centers = np.array([det.center for det in detections], dtype=np.float32)
            distances = np.linalg.norm(track_centers[:, None, :] - det_centers[None, :, :], axis=2)
            for track_idx, det_idx in sorted(
                np.ndindex(distances.shape),
                key=lambda pair: distances[pair[0], pair[1]],
            ):
                track_id = track_ids[track_idx]
                if track_id not in unmatched_tracks or det_idx not in unmatched_detections:
                    continue
                if distances[track_idx, det_idx] > self.max_distance:
                    continue
                self._update_track(track_id, detections[det_idx])
                unmatched_tracks.remove(track_id)
                unmatched_detections.remove(det_idx)

        for det_idx in unmatched_detections:
            self._create_track(detections[det_idx])
        for track_id in list(unmatched_tracks):
            self.tracks[track_id].missed += 1
            if self.tracks[track_id].missed > self.max_missed:
                del self.tracks[track_id]
        return detections

    def histories(self) -> dict[int, list[tuple[float, float]]]:
        return {track_id: list(track.history) for track_id, track in self.tracks.items()}

    def labels(self) -> dict[int, str]:
        return {track_id: track.label for track_id, track in self.tracks.items()}

    def _create_track(self, detection: Detection) -> None:
        track_id = self._next_id
        self._next_id += 1
        history: deque[tuple[float, float]] = deque(maxlen=self.history_size)
        history.append(detection.center)
        self.tracks[track_id] = TrackState(
            track_id=track_id,
            label=detection.label,
            center=detection.center,
            history=history,
        )
        detection.track_id = track_id

    def _update_track(self, track_id: int, detection: Detection) -> None:
        track = self.tracks[track_id]
        track.center = detection.center
        track.label = detection.label
        track.missed = 0
        track.history.append(detection.center)
        detection.track_id = track_id

