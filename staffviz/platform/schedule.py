"""Shift, break and weekly-off times in the site's own time zone."""

from __future__ import annotations

from datetime import datetime, time, timedelta
from typing import List, Optional, Tuple
from zoneinfo import ZoneInfo

DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def _clock(text: str) -> time:
    hour, minute = str(text).split(":")
    return time(int(hour), int(minute))


class Schedule:
    """With no shifts configured, every moment counts as working time."""

    def __init__(self, config: Optional[dict], timezone: str):
        config = config or {}
        self.zone = ZoneInfo(timezone)
        self.shifts: List[Tuple[set, time, time]] = [
            ({d.lower()[:3] for d in s.get("days", DAYS)}, _clock(s["start"]), _clock(s["end"]))
            for s in config.get("shifts") or []
        ]
        self.breaks = [(_clock(b["start"]), _clock(b["end"])) for b in config.get("breaks") or []]
        self.holidays = {str(d) for d in config.get("holidays") or []}

    def working(self, at: float) -> bool:
        local = datetime.fromtimestamp(at, self.zone)
        now = local.time()
        if any(self._within(now, a, b) for a, b in self.breaks):
            return False
        if not self.shifts:
            return str(local.date()) not in self.holidays
        for days, start, end in self.shifts:
            overnight = end <= start
            # After midnight a night shift still belongs to the day it began.
            day = local - timedelta(days=1) if overnight and now < end else local
            if self._within(now, start, end) and DAYS[day.weekday()] in days:
                return str(day.date()) not in self.holidays
        return False

    @staticmethod
    def _within(now: time, start: time, end: time) -> bool:
        return start <= now < end if start < end else (now >= start or now < end)
