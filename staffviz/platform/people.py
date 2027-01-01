"""What the detector reports for one person in one frame. No identity, no face data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .geometry import Box, Point

NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12
UPPER_BODY = (NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST)

Joint = Tuple[float, float, float]  # x, y (normalised), confidence


@dataclass
class Person:
    track_id: int  # temporary tracker number, -1 when the tracker has none yet
    confidence: float
    box: Box  # normalised
    joints: List[Joint] = field(default_factory=list)  # COCO-17 order

    def joint(self, index: int, min_conf: float) -> Optional[Point]:
        if index >= len(self.joints):
            return None
        x, y, c = self.joints[index]
        return (x, y) if c >= min_conf and (x > 0 or y > 0) else None

    def anchor(self, min_conf: float = 0.4) -> Point:
        """Where the person sits or stands: middle of the hips, else low in the box."""
        hips = [p for p in (self.joint(L_HIP, min_conf), self.joint(R_HIP, min_conf)) if p]
        if hips:
            return sum(p[0] for p in hips) / len(hips), sum(p[1] for p in hips) / len(hips)
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, y1 + 0.65 * (y2 - y1)

    def to_list(self) -> list:
        return [
            self.track_id,
            round(self.confidence, 3),
            [round(v, 5) for v in self.box],
            [[round(x, 5), round(y, 5), round(c, 2)] for x, y, c in self.joints],
        ]

    @classmethod
    def from_list(cls, raw: list) -> "Person":
        return cls(raw[0], raw[1], tuple(raw[2]), [tuple(j) for j in raw[3]])
