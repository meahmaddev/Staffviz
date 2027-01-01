"""report.html: one file with the timeline of every station and a picture of every alert."""

from __future__ import annotations

import base64
import csv
import json
from datetime import datetime
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

LOOK = {
    "working": ("#3f9b52", "Kaam ho raha hai"),
    "still": ("#e3b505", "Harkat nahi, waqt gin raha hai"),
    "idle": ("#f07814", "Idle alert"),
    "empty": ("#f3dc8a", "Khali, waqt gin raha hai"),
    "away": ("#d63a3a", "Away alert"),
    "machine_wait": ("#4a90c2", "Machine ka intezar"),
    "unclear": ("#b5b5b5", "Saaf nahi"),
    "off": ("#dedede", "Shift se bahar ya break"),
}
KIND = {"idle_candidate": "Idle", "away_candidate": "Away"}


def write_report(out: Path, zone: ZoneInfo) -> None:
    with (out / "timeline.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    events = {}
    for line in (out / "events.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        events[record["event_id"]] = record  # "ended" replaces "raised"

    total = max(float(rows[-1]["second"]), 0.001)
    lanes, used = [], set()
    for sid in dict.fromkeys(r["station_id"] for r in rows):
        mine = [r for r in rows if r["station_id"] == sid]
        parts, begin = [], 0
        for i in range(1, len(mine) + 1):
            if i < len(mine) and mine[i]["state"] == mine[begin]["state"]:
                continue
            a = float(mine[begin]["second"])
            b = float(mine[i]["second"]) if i < len(mine) else total
            state = mine[begin]["state"]
            used.add(state)
            parts.append(
                f'<i style="left:{100 * a / total:.2f}%;width:{100 * (b - a) / total:.2f}%;background:{LOOK[state][0]}"'
                f' title="{LOOK[state][1]}: {a:.0f}s se {b:.0f}s"></i>'
            )
            begin = i
        lanes.append(f"<h3>{escape(sid)}</h3><div class=lane>{''.join(parts)}</div>")
    key = "".join(f'<span><b style="background:{c}"></b>{t}</span>' for s, (c, t) in LOOK.items() if s in used)

    cards = []
    for e in sorted(events.values(), key=lambda r: r["started_at"]):
        start = datetime.fromisoformat(e["started_at"].replace("Z", "+00:00")).astimezone(zone)
        image = ""
        for name in e["evidence_ids"]:
            path = out / "evidence" / name
            if path.is_file():
                data = base64.b64encode(path.read_bytes()).decode()
                image = f'<img alt="Alert ke waqt ki tasveer" src="data:image/jpeg;base64,{data}">'
        cards.append(
            f"<article><h3>{KIND[e['type']]}: {escape(e['station_id'])}</h3>"
            f"<p>{start:%H:%M:%S} se, {e['duration_s']} second. Supervisor ka faisla baqi hai.</p>{image}</article>"
        )
    speed = f", AI {summary['detector_ms_per_frame']} ms per frame" if summary["detector_ms_per_frame"] else ""
    (out / "report.html").write_text(
        f"""<!doctype html><html lang="ur-Latn"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>StaffViz Pilot 1 report</title><style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:1000px;margin:32px auto;padding:0 16px;color:#1b1b1b;background:#fff}}
h1{{font-size:28px;margin:0}}h3{{margin:18px 0 6px}}.lane{{position:relative;height:34px;background:#eee}}
.lane i{{position:absolute;top:0;bottom:0}}.ends{{display:flex;justify-content:space-between;font-size:14px}}
.key span{{margin-right:18px;white-space:nowrap}}.key b{{display:inline-block;width:14px;height:14px;margin-right:6px;vertical-align:-2px}}
article{{margin:24px 0;border-top:1px solid #ccc}}img{{width:100%}}</style>
<h1>StaffViz Pilot 1 report</h1>
<p>{len(events)} alert, {summary['video_seconds']:.0f} second ki video. {escape(summary['model'])} on {escape(summary.get('gpu', summary['device']))}{speed}.</p>
{''.join(lanes)}<div class=ends><span>0s</span><span>{total:.0f}s</span></div><p class=key>{key}</p>
<h2>Alerts</h2>{''.join(cards) or '<p>Koi alert nahi bana.</p>'}
<p>Alert sirf ek ishara hai. Asal faisla supervisor karta hai.</p></html>""",
        encoding="utf-8",
    )
