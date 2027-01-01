"""Person detection, pose and anonymous tracking.

Only this file knows about Ultralytics. Its free licence is AGPL-3.0, so before a
commercial delivery either buy its licence or replace this class; nothing else changes.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from .people import Person


class PersonDetector:
    def __init__(self, model: str, confidence: float, image_size: int, device: Optional[str] = None):
        import torch
        from ultralytics import YOLO

        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.confidence = confidence
        self.image_size = image_size
        self.name = model
        self.model = YOLO(model)

    def __call__(self, frame: np.ndarray) -> List[Person]:
        result = self.model.track(
            frame,
            persist=True,
            classes=[0],
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            tracker="bytetrack.yaml",
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        h, w = frame.shape[:2]
        size = np.array([w, h, w, h], dtype=float)
        xyxy = boxes.xyxy.cpu().numpy() / size
        conf = boxes.conf.cpu().numpy()
        ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [-1] * len(conf)
        joints = None
        if result.keypoints is not None and result.keypoints.conf is not None:
            xy = result.keypoints.xy.cpu().numpy() / size[:2]
            joints = np.concatenate([xy, result.keypoints.conf.cpu().numpy()[..., None]], axis=2)
        return [
            Person(
                int(ids[i]),
                float(conf[i]),
                tuple(float(v) for v in xyxy[i]),
                [tuple(float(v) for v in j) for j in joints[i]] if joints is not None else [],
            )
            for i in range(len(conf))
        ]
