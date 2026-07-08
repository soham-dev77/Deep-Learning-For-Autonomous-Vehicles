from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field


@dataclass(slots=True)
class SoundAlert:
    cooldown_seconds: float = 2.0
    frequency_hz: int = 880
    duration_ms: int = 220
    _last_alert: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        self._last_alert = 0.0

    def beep(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_alert < self.cooldown_seconds:
            return
        self._last_alert = now
        if sys.platform.startswith("win"):
            try:
                import winsound

                winsound.Beep(self.frequency_hz, self.duration_ms)
                return
            except Exception:
                pass
        try:
            import pygame

            pygame.mixer.init()
            sound = pygame.mixer.Sound(buffer=_make_square_wave(self.frequency_hz, self.duration_ms))
            sound.play()
            time.sleep(self.duration_ms / 1000.0)
            return
        except Exception:
            print("\a", end="", flush=True)


def _make_square_wave(frequency_hz: int, duration_ms: int, sample_rate: int = 22050) -> bytes:
    import array
    import math

    samples = int(sample_rate * duration_ms / 1000)
    wave = array.array("h")
    for i in range(samples):
        value = 12000 if math.sin(2 * math.pi * frequency_hz * i / sample_rate) >= 0 else -12000
        wave.append(value)
    return wave.tobytes()
