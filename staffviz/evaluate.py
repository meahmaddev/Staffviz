"""Compare alerts with what a supervisor saw in the same video.

    python -m staffviz.evaluate --events output/events.jsonl --labels labels/ch12.csv \
        --start 2026-11-18T15:00:54+05:00

Labels are a CSV: type,station_id,start_s,end_s (seconds from the start of the clip,
type = idle or away). Label only what lasts at least as long as the configured limit.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from typing import List, Tuple

Span = Tuple[str, str, float, float]


def _overlap(a: Span, b: Span) -> float:
    inter = min(a[3], b[3]) - max(a[2], b[2])
    union = max(a[3], b[3]) - min(a[2], b[2])
    return max(0.0, inter) / union if union > 0 else 0.0


def compare(alerts: List[Span], labels: List[Span], tolerance: float, overlap: float):
    """Each alert may match one label: same type and station, close start, enough overlap."""
    pairs = sorted(
        ((_overlap(a, t), i, j) for i, a in enumerate(alerts) for j, t in enumerate(labels)
         if a[:2] == t[:2] and abs(a[2] - t[2]) <= tolerance and _overlap(a, t) >= overlap),
        reverse=True,
    )
    used_a, used_t = set(), set()
    for _, i, j in pairs:
        if i not in used_a and j not in used_t:
            used_a.add(i)
            used_t.add(j)
    return used_a, used_t


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--events", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--start", required=True, help="same value as for the run")
    p.add_argument("--tolerance", type=float, default=10, help="allowed difference at the start, seconds")
    p.add_argument("--overlap", type=float, default=0.5)
    args = p.parse_args(argv)
    zero = datetime.fromisoformat(args.start.replace("Z", "+00:00")).timestamp()

    latest = {}
    with open(args.events, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            latest[r["event_id"]] = r
    alerts: List[Span] = []
    for r in latest.values():
        begin = datetime.fromisoformat(r["started_at"].replace("Z", "+00:00")).timestamp() - zero
        alerts.append((r["type"].split("_")[0], r["station_id"], begin, begin + r["duration_s"]))
    with open(args.labels, newline="", encoding="utf-8") as f:
        labels = [(r["type"], r["station_id"], float(r["start_s"]), float(r["end_s"])) for r in csv.DictReader(f)]

    good, found = compare(alerts, labels, args.tolerance, args.overlap)
    for kind in ("idle", "away", "total"):
        a = [i for i, x in enumerate(alerts) if kind in (x[0], "total")]
        t = [j for j, x in enumerate(labels) if kind in (x[0], "total")]
        tp_a, tp_t = sum(i in good for i in a), sum(j in found for j in t)
        precision = f"{100 * tp_a / len(a):.0f}% ({tp_a}/{len(a)})" if a else "koi alert nahi"
        recall = f"{100 * tp_t / len(t):.0f}% ({tp_t}/{len(t)})" if t else "koi label nahi"
        print(f"{kind:6s} precision {precision:16s} recall {recall}")
    for i, x in enumerate(alerts):
        if i not in good:
            print(f"ghalat alert: {x[0]} {x[1]} {x[2]:.0f}s se {x[3]:.0f}s")
    for j, x in enumerate(labels):
        if j not in found:
            print(f"chhoot gaya: {x[0]} {x[1]} {x[2]:.0f}s se {x[3]:.0f}s")
    if len(labels) < 30:
        print(f"Dhyan dein: sirf {len(labels)} label hain. 90% ka daawa karne ke liye ye bohat kam hain.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
