"""Video in: a recorded file (every frame counts) or a live camera (newest frame wins)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np


@dataclass
class Tick:
    time: float  # real time of the picture, seconds since 1970 (UTC)
    frame: Optional[np.ndarray]  # None: the camera gave nothing usable
    problem: Optional[str] = None  # no_signal | dark | frozen


class PictureCheck:
    """Notices a covered (dark) or frozen camera that still sends pictures."""

    def __init__(self, dark_level: float = 12.0, frozen_seconds: float = 15.0):
        self.dark_level = dark_level
        self.frozen_seconds = frozen_seconds
        self._last: Optional[np.ndarray] = None
        self._changed_at: Optional[float] = None

    def __call__(self, frame: np.ndarray, now: float) -> Optional[str]:
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        if self._last is None or not np.array_equal(small, self._last):
            self._changed_at = now
        self._last = small
        if float(small.mean()) < self.dark_level:
            return "dark"
        if now - self._changed_at >= self.frozen_seconds:
            return "frozen"
        return None


class FileVideo:
    """Recorded clip. `start` is the real time shown in its first frame."""

    def __init__(self, path: str, start: datetime, fps: float, max_seconds: Optional[float] = None):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Video nahi mili: {path}")
        self.path, self.start, self.fps, self.max_seconds = path, start.timestamp(), fps, max_seconds
        self.live = False

    def __iter__(self) -> Iterator[Tick]:
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise RuntimeError(f"Video khul nahi saki: {self.path}")
        source_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        check = PictureCheck()
        index, due = 0, 0.0
        try:
            while cap.grab():
                at = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if at <= 0 and index:
                    at = index / source_fps
                index += 1
                if self.max_seconds is not None and at > self.max_seconds:
                    break
                if at + 1e-6 < due:
                    continue
                due = max(due + 1.0 / self.fps, at)
                ok, frame = cap.retrieve()
                now = self.start + at
                yield Tick(now, frame if ok else None, check(frame, now) if ok else "no_signal")
        finally:
            cap.release()


class LiveVideo:
    """RTSP or HTTP camera. Reconnects by itself for as long as the program runs.

    A thread keeps only the newest frame, so slow processing never builds up a delay.
    While the camera is down it still ticks (problem="no_signal"), so the rules can
    say "unclear" instead of "away".
    """

    def __init__(self, url: str, fps: float, max_seconds: Optional[float] = None, stale_seconds: float = 3.0):
        self.url, self.fps, self.max_seconds, self.stale_seconds = url, fps, max_seconds, stale_seconds
        self.live = True
        self.reconnects = 0
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_at = 0.0
        self._stop = threading.Event()

    def _open(self):
        return cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)

    def _reader(self) -> None:
        wait = 1.0
        opened_before = False
        while not self._stop.is_set():
            cap = self._open()
            if cap.isOpened():
                if opened_before:
                    self.reconnects += 1
                opened_before = True
                while not self._stop.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    wait = 1.0
                    with self._lock:
                        self._frame, self._frame_at = frame, time.time()
            cap.release()
            if self._stop.wait(wait):
                return
            print(f"[camera] connection toota, dobara koshish ({wait:.0f}s ruk kar)", flush=True)
            wait = min(wait * 2, 30.0)

    def __iter__(self) -> Iterator[Tick]:
        thread = threading.Thread(target=self._reader, daemon=True)
        thread.start()
        check = PictureCheck()
        began, last_sent = time.time(), 0.0
        try:
            while self.max_seconds is None or time.time() - began < self.max_seconds:
                loop = time.time()
                with self._lock:
                    frame, at = self._frame, self._frame_at
                if frame is None or loop - at > self.stale_seconds:
                    yield Tick(loop, None, "no_signal")
                elif at > last_sent:
                    last_sent = at
                    yield Tick(at, frame, check(frame, at))
                time.sleep(max(0.0, 1.0 / self.fps - (time.time() - loop)))
        finally:
            self._stop.set()
            thread.join(timeout=5)
