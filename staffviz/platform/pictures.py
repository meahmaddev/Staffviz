"""Everything drawn or saved: privacy masks, blurred heads, evidence, preview video."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterable, List, Sequence

import cv2
import numpy as np

from .geometry import Point
from .people import L_EAR, L_EYE, L_SHOULDER, NOSE, R_EAR, R_EYE, R_SHOULDER, Person

COLOURS = {  # BGR
    "working": (90, 190, 60),
    "still": (0, 200, 230),
    "idle": (0, 120, 255),
    "empty": (0, 200, 230),
    "away": (50, 50, 230),
    "machine_wait": (200, 160, 60),
    "unclear": (170, 170, 170),
    "off": (120, 120, 120),
}


def pixels(poly: Sequence[Point], frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    return np.array([[int(x * w), int(y * h)] for x, y in poly], dtype=np.int32)


def apply_masks(frame: np.ndarray, masks: Iterable[Sequence[Point]]) -> None:
    for mask in masks:
        cv2.fillPoly(frame, [pixels(mask, frame)], (0, 0, 0))


def blur_heads(frame: np.ndarray, people: Iterable[Person]) -> None:
    """Blur the head of everyone detected. Someone the detector missed stays visible."""
    h, w = frame.shape[:2]
    for person in people:
        x1, y1, x2, y2 = person.box
        points = [p for p in (person.joint(i, 0.3) for i in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR)) if p]
        left, right = person.joint(L_SHOULDER, 0.3), person.joint(R_SHOULDER, 0.3)
        size = 0.13 * (y2 - y1) * h
        if left and right:
            size = max(size, 0.55 * abs(left[0] - right[0]) * w)
        if points:
            cx = sum(p[0] for p in points) / len(points) * w
            cy = sum(p[1] for p in points) / len(points) * h
        else:
            cx, cy = (x1 + x2) / 2 * w, y1 * h + size
        a, b = max(0, int(cx - size)), min(w, int(cx + size))
        c, d = max(0, int(cy - 1.2 * size)), min(h, int(cy + size))
        if b - a < 4 or d - c < 4:
            continue
        tiny = cv2.resize(frame[c:d, a:b], (6, 6), interpolation=cv2.INTER_AREA)
        frame[c:d, a:b] = cv2.resize(tiny, (b - a, d - c), interpolation=cv2.INTER_LINEAR)


def _label(frame: np.ndarray, text: str, x: int, y: int, colour) -> None:
    scale = frame.shape[0] / 1080 * 0.9
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = min(max(0, x), frame.shape[1] - tw - 8), max(th + 8, y)
    cv2.rectangle(frame, (x, y - th - 8), (x + tw + 8, y + 4), colour, -1)
    cv2.putText(frame, text, (x + 4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 2, cv2.LINE_AA)


def annotate(frame: np.ndarray, people: List[Person], stations, clock: str, hide_heads: bool) -> np.ndarray:
    out = frame.copy()
    if hide_heads:
        blur_heads(out, people)
    operators = {id(op.person): op for s in stations for op in s.operators if op.confirmed}
    h, w = out.shape[:2]
    for person in people:
        op = operators.get(id(person))
        x1, y1, x2, y2 = person.box
        a, b = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
        colour = COLOURS.get(op.activity, COLOURS["unclear"]) if op else (150, 150, 150)
        cv2.rectangle(out, a, b, colour, 3 if op else 1)
        if op and op.movement is not None:
            _label(out, f"{op.label} move {op.movement:.2f}", a[0], b[1], colour)
    for station in stations:
        colour = COLOURS[station.state]
        area = pixels(station.config.area, out)
        cv2.polylines(out, [area], True, colour, 3)
        if station.config.work_area:
            cv2.polylines(out, [pixels(station.config.work_area, out)], True, colour, 1)
        clock_text = ""
        if station.state in ("empty", "away"):
            clock_text = f" {station.now - station.empty_since:.0f}s"
        elif station.state in ("still", "idle"):
            clock_text = f" {max(op.still_for for op in station.operators):.0f}s"
        _label(out, f"{station.config.id}: {station.state}{clock_text}", int(area[:, 0].min()), int(area[:, 1].min()), colour)
    _label(out, clock, 10, 40, (230, 230, 230))
    return out


class VideoWriter:
    """MP4 that also plays in a browser when ffmpeg is installed."""

    def __init__(self, path: Path, fps: float, height: int = 720):
        self.path, self.fps, self.height = path, fps, height
        self._pipe = None
        self._writer = None

    def write(self, frame: np.ndarray) -> None:
        w = int(round(frame.shape[1] * self.height / frame.shape[0] / 2)) * 2
        frame = cv2.resize(frame, (w, self.height), interpolation=cv2.INTER_AREA)
        if self._pipe is None and self._writer is None:
            if shutil.which("ffmpeg"):
                self._pipe = subprocess.Popen(
                    ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{self.height}",
                     "-r", str(self.fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                     "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)],
                    stdin=subprocess.PIPE,
                )
            else:
                self._writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, self.height))
        if self._pipe:
            self._pipe.stdin.write(frame.tobytes())
        else:
            self._writer.write(frame)

    def close(self) -> None:
        if self._pipe:
            self._pipe.stdin.close()
            self._pipe.wait()
        if self._writer:
            self._writer.release()
