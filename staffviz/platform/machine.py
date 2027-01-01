"""Machine state, read-only. Today from a CSV file; later the SCADA adapter fills the same role."""

from __future__ import annotations

import csv
from bisect import bisect_right
from datetime import datetime
from typing import Dict, List, Optional, Tuple

STATES = {"ready", "running", "wait", "stopped", "fault"}


class MachineLog:
    """CSV with the columns time,station_id,state. Time is ISO 8601 with its offset."""

    def __init__(self, path: Optional[str], valid_seconds: float = 600):
        self.valid_seconds = valid_seconds
        self.rows: Dict[str, List[Tuple[float, str]]] = {}
        if not path:
            return
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                state = row["state"].strip().lower()
                if state not in STATES:
                    raise ValueError(f"machine state '{state}' in mein se hona chahiye: {sorted(STATES)}")
                at = datetime.fromisoformat(row["time"].strip().replace("Z", "+00:00"))
                if at.tzinfo is None:
                    raise ValueError("machine time mein offset likhein, maslan 2026-11-18T15:00:54+05:00")
                self.rows.setdefault(row["station_id"].strip(), []).append((at.timestamp(), state))
        for rows in self.rows.values():
            rows.sort()

    def state(self, station_id: str, at: float) -> Optional[str]:
        """None when there is no signal or the last one is too old to trust."""
        rows = self.rows.get(station_id)
        if not rows:
            return None
        i = bisect_right(rows, (at, "~")) - 1
        if i < 0 or at - rows[i][0] > self.valid_seconds:
            return None
        return rows[i][1]
