"""Run Pilot 1 on a recorded clip or a live camera.

    python -m staffviz.pilots.workstation.run --config config/ch12_test.yaml \
        --video clip.mp4 --start 2026-11-18T15:00:54+05:00
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Iterator, List, Optional, Tuple
from zoneinfo import ZoneInfo

import cv2
import yaml

from staffviz.platform.events import EventLog, to_record
from staffviz.platform.machine import MachineLog
from staffviz.platform.people import Person
from staffviz.platform.pictures import VideoWriter, annotate, apply_masks
from staffviz.platform.schedule import Schedule
from staffviz.platform.video import FileVideo, LiveVideo, Tick

from .report import write_report
from .rules import RULE_VERSION, Rules, Station, StationConfig


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="StaffViz Pilot 1: workstation activity")
    p.add_argument("--config", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", help="recorded clip")
    source.add_argument("--camera", help="live camera address, rtsp://... or http://...")
    p.add_argument("--start", help="real time in the clip's first frame, e.g. 2026-11-18T15:00:54+05:00")
    p.add_argument("--out", default="output")
    p.add_argument("--device", help="cuda:0 or cpu (default: GPU when there is one)")
    p.add_argument("--machine", help="CSV with the machine states")
    p.add_argument("--max-seconds", type=float)
    p.add_argument("--detections", help="reuse detections.jsonl.gz of an earlier run: no GPU needed, for tuning rules")
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--live-view", type=int, metavar="PORT")
    return p.parse_args(argv)


def load_stations(config: dict, rules: Rules, aspect: float) -> List[Station]:
    stations = []
    for item in config["stations"]:
        spec = StationConfig(
            id=item["id"],
            name=item.get("name", item["id"]),
            area=[tuple(p) for p in item["area"]],
            work_area=[tuple(p) for p in item["work_area"]] if item.get("work_area") else None,
            max_operators=int(item.get("max_operators", 1)),
            needs_machine=bool(item.get("needs_machine", False)),
        )
        if not 1 <= spec.max_operators <= 2:
            raise ValueError(f"{spec.id}: max_operators 1 ya 2 ho sakta hai")
        for x, y in spec.area + (spec.work_area or []):
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError(f"{spec.id}: zone ke points 0 aur 1 ke darmiyan hone chahiye")
        stations.append(Station(spec, rules, aspect))
    if len({s.config.id for s in stations}) != len(stations):
        raise ValueError("do stations ka id ek jaisa hai")
    return stations


def saved_detections(path: str) -> Iterator[Tuple[float, List[Person]]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            at, people = json.loads(line)
            yield at, [Person.from_list(p) for p in people]


def clip_start(text: Optional[str], zone: ZoneInfo) -> datetime:
    if not text:
        sys.exit("--start dein: clip ke pehle frame par camera ki ghari ka waqt, maslan 2026-11-18T15:00:54+05:00")
    at = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return at if at.tzinfo else at.replace(tzinfo=zone)


def main(argv=None) -> int:
    args = parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    zone = ZoneInfo(config["site"]["timezone"])
    fps = float(config["camera"].get("fps", 5))
    rules = Rules.from_config(config.get("rules"))
    schedule = Schedule(config.get("schedule"), config["site"]["timezone"])
    machine = MachineLog(args.machine)
    privacy = config.get("privacy") or {}
    masks = privacy.get("masks") or []
    hide_heads = bool(privacy.get("blur_heads", True))

    if args.video:
        source = FileVideo(args.video, clip_start(args.start, zone), fps, args.max_seconds)
    else:
        source = LiveVideo(args.camera, fps, args.max_seconds)

    out = Path(args.out)
    evidence = out / "evidence"
    if evidence.exists():
        shutil.rmtree(evidence)
    evidence.mkdir(parents=True)

    replay = detector = None
    if args.detections:
        replay = {round(at, 2): people for at, people in saved_detections(args.detections)}
        model_name = "replayed-detections"
    else:
        from staffviz.platform.detector import PersonDetector

        spec = config["detector"]
        detector = PersonDetector(spec["model"], float(spec["confidence"]), int(spec["image_size"]), args.device)
        model_name = f"{Path(detector.name).stem}@{detector.image_size}"
        print(f"Model {model_name}, device {detector.device}", flush=True)

    live_view = None
    if args.live_view:
        from staffviz.platform.live_view import LiveView

        live_view = LiveView(args.live_view)
        live_view.start()

    log = EventLog(out / "events.jsonl")
    timeline_file = (out / "timeline.csv").open("w", newline="", encoding="utf-8")
    timeline = csv.writer(timeline_file)
    timeline.writerow(["time", "second", "station_id", "state", "operators", "movement"])
    save_det = None if replay is not None else gzip.open(out / "detections.jsonl.gz", "wt", encoding="utf-8")
    preview = None if args.no_preview else VideoWriter(out / "preview.mp4", fps)

    stations: List[Station] = []
    records: List[dict] = []
    ticks = lost = 0
    detect_seconds = 0.0
    first = last = None
    began = time.time()

    def handle(event, picture) -> None:
        if event.ended is None and picture is not None:
            name = f"{event.id}.jpg"
            cv2.imwrite(str(evidence / name), picture, [cv2.IMWRITE_JPEG_QUALITY, 88])
            event.evidence.append(name)
        record = to_record(event, config["site"]["id"], config["camera"]["id"], model_name, RULE_VERSION)
        records.append(record)
        log.write(record)
        local = datetime.fromtimestamp(event.started, zone).strftime("%H:%M:%S")
        print(f"[{record['phase']}] {event.type} {event.station_id} {local} se, {record['duration_s']}s", flush=True)

    try:
        for tick in source:
            first = tick.time if first is None else first
            last = tick.time
            ticks += 1
            people: List[Person] = []
            if tick.frame is not None:
                if not stations:
                    h, w = tick.frame.shape[:2]
                    stations = load_stations(config, rules, w / h)
                apply_masks(tick.frame, masks)
                if replay is not None:
                    people = replay.get(round(tick.time, 2), [])
                elif tick.problem is None:
                    t0 = time.time()
                    people = detector(tick.frame)
                    detect_seconds += time.time() - t0
            elif not stations:
                stations = load_stations(config, rules, 16 / 9)
            if tick.problem:
                lost += 1
            if save_det:
                save_det.write(json.dumps([round(tick.time, 3), [p.to_list() for p in people]]) + "\n")

            working_time = schedule.working(tick.time)
            changed = []
            for station in stations:
                sid = station.config.id
                changed += station.update(tick.time, people, tick.problem, machine.state(sid, tick.time), working_time)
                moves = [op.movement for op in station.operators if op.confirmed and op.movement is not None]
                timeline.writerow([
                    datetime.fromtimestamp(tick.time, zone).isoformat(timespec="milliseconds"),
                    f"{tick.time - first:.2f}", sid, station.state,
                    sum(op.confirmed for op in station.operators), f"{max(moves):.3f}" if moves else "",
                ])

            picture = None
            if tick.frame is not None and (preview or live_view or any(e.ended is None for e in changed)):
                clock = datetime.fromtimestamp(tick.time, zone).strftime("%Y-%m-%d %H:%M:%S")
                picture = annotate(tick.frame, people, stations, clock, hide_heads)
                if preview:
                    preview.write(picture)
                if live_view:
                    live_view.push(picture)
            for event in changed:
                handle(event, picture)
            if ticks % 200 == 0:
                print(f"... {tick.time - first:.0f}s video, {time.time() - began:.0f}s lage", flush=True)
    except KeyboardInterrupt:
        print("\nCtrl+C: output save ho raha hai")
    finally:
        if last is not None:
            for station in stations:
                for event in station.finish(last):
                    handle(event, None)
        log.close()
        timeline_file.close()
        if save_det:
            save_det.close()
        if preview:
            preview.close()
        if live_view:
            live_view.stop()

    if first is None:
        sys.exit("Video mein se koi frame nahi mila")
    summary = {
        "video_seconds": round(last - first, 1),
        "frames_checked": ticks,
        "frames_without_picture": lost,
        "alerts": sum(r["phase"] == "raised" for r in records),
        "model": model_name,
        "device": detector.device if detector else "none",
        "detector_ms_per_frame": round(1000 * detect_seconds / max(ticks - lost, 1), 1) if detector else None,
        "run_seconds": round(time.time() - began, 1),
        "camera_reconnects": getattr(source, "reconnects", 0),
        "rules": rules.__dict__,
    }
    if detector and detector.device.startswith("cuda"):
        import torch

        summary["gpu"] = torch.cuda.get_device_name(0)
        summary["gpu_memory_mb"] = round(torch.cuda.max_memory_reserved(0) / 2**20)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(out, zone)
    print(f"\nMukammal: {summary['alerts']} alert(s). Dekhne ke liye {out / 'report.html'} kholein.")
    if summary["detector_ms_per_frame"]:
        ms = summary["detector_ms_per_frame"]
        print(f"AI ko ek frame par {ms} ms lage. {fps:g} fps ke liye {1000 / fps:.0f} ms tak theek hai.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
