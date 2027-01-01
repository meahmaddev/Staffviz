"""The event format every pilot writes (section 6 of the StaffViz guide)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import IO

SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "StaffVizEvent",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "event_id", "type", "phase", "site_id", "camera_id", "station_id", "started_at", "raised_at",
        "duration_s", "confidence", "state", "notify", "evidence_ids", "model_version", "rule_version", "schema_version",
    ],
    "properties": {
        "event_id": {"type": "string", "format": "uuid"},
        "type": {"enum": ["idle_candidate", "away_candidate"]},
        "phase": {"enum": ["raised", "ended"]},
        "site_id": {"type": "string"},
        "camera_id": {"type": "string"},
        "station_id": {"type": "string"},
        "operator_slot": {"type": ["string", "null"]},
        "work_order_id": {"type": ["string", "null"]},
        "started_at": {"type": "string", "format": "date-time"},
        "raised_at": {"type": "string", "format": "date-time"},
        "ended_at": {"type": ["string", "null"], "format": "date-time"},
        "duration_s": {"type": "integer", "minimum": 0},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "state": {"enum": ["pending_review", "confirmed", "dismissed"]},
        "reason": {"type": "string"},
        "end_reason": {"type": ["string", "null"]},
        "notify": {"type": "boolean"},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
        "model_version": {"type": "string"},
        "rule_version": {"type": "string"},
        "schema_version": {"const": "1"},
    },
}


def utc(at: float) -> str:
    return datetime.fromtimestamp(at, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def to_record(event, site_id: str, camera_id: str, model: str, rules: str) -> dict:
    until = event.ended if event.ended is not None else event.raised
    return {
        "event_id": event.id,
        "type": event.type,
        "phase": "ended" if event.ended is not None else "raised",
        "site_id": site_id,
        "camera_id": camera_id,
        "station_id": event.station_id,
        "operator_slot": event.operator,
        "work_order_id": None,
        "started_at": utc(event.started),
        "raised_at": utc(event.raised),
        "ended_at": utc(event.ended) if event.ended is not None else None,
        "duration_s": int(round(until - event.started)),
        "confidence": event.confidence,
        "state": "pending_review",
        "reason": event.reason,
        "end_reason": event.end_reason,
        "notify": event.notify,
        "evidence_ids": list(event.evidence),
        "model_version": model,
        "rule_version": rules,
        "schema_version": "1",
    }


class EventLog:
    """One JSON object per line: "raised" when an alert starts, "ended" when it is over."""

    def __init__(self, path: Path):
        self._file: IO[str] = path.open("w", encoding="utf-8")

    def write(self, record: dict) -> None:
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()
