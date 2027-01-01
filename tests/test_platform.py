import json
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from zoneinfo import ZoneInfo

import cv2
import jsonschema
import numpy as np
import pytest

from staffviz.evaluate import compare
from staffviz.pilots.workstation.rules import RULE_VERSION, Event
from staffviz.platform.events import SCHEMA, to_record
from staffviz.platform.machine import MachineLog
from staffviz.platform.people import Person
from staffviz.platform.pictures import blur_heads
from staffviz.platform.schedule import Schedule
from staffviz.platform.video import FileVideo, LiveVideo, PictureCheck

PK = ZoneInfo("Asia/Karachi")


def at(text):
    return datetime.fromisoformat(text).replace(tzinfo=PK).timestamp()


def test_schedule():
    s = Schedule(
        {"shifts": [{"days": ["mon", "wed"], "start": "08:00", "end": "17:00"}, {"days": ["wed"], "start": "22:00", "end": "06:00"}],
         "breaks": [{"start": "13:00", "end": "13:45"}], "holidays": ["2026-12-28"]}, "Asia/Karachi")
    assert s.working(at("2026-12-23T09:00"))  # Wednesday
    assert not s.working(at("2026-12-23T13:10"))  # break
    assert not s.working(at("2026-12-22T09:00"))  # Tuesday
    assert not s.working(at("2026-12-28T09:00"))  # holiday Monday
    assert s.working(at("2026-12-24T05:00"))  # night shift that began on Wednesday
    assert not s.working(at("2026-12-23T05:00"))
    assert Schedule(None, "Asia/Karachi").working(at("2026-12-27T03:00"))


def test_event_matches_schema():
    e = Event("away_candidate", "WS-01", None, 1000.25, 1015.4, 0.98, "no_operator_in_area", True, evidence=["a.jpg"])
    jsonschema.validate(to_record(e, "s", "c", "m", RULE_VERSION), SCHEMA)
    e.ended = 1040.9
    record = to_record(e, "s", "c", "m", RULE_VERSION)
    jsonschema.validate(record, SCHEMA)
    assert record["phase"] == "ended" and record["duration_s"] == 41
    assert json.loads(json.dumps(record))["started_at"] == "1970-01-01T00:16:40.250Z"


def test_machine_log(tmp_path):
    f = tmp_path / "m.csv"
    f.write_text("time,station_id,state\n2026-12-23T10:00:00+05:00,WS,running\n2026-12-23T10:05:00+05:00,WS,fault\n")
    log = MachineLog(str(f), valid_seconds=600)
    assert log.state("WS", at("2026-12-23T09:59")) is None
    assert log.state("WS", at("2026-12-23T10:01")) == "running"
    assert log.state("WS", at("2026-12-23T10:06")) == "fault"
    assert log.state("WS", at("2026-12-23T10:30")) is None  # too old to trust


def test_dark_and_frozen_picture():
    check = PictureCheck(frozen_seconds=5)
    noise = np.random.default_rng(0)
    picture = noise.integers(60, 200, (90, 160, 3), dtype=np.uint8)
    assert check(picture, 0) is None
    assert check(picture, 6) == "frozen"
    assert check(noise.integers(60, 200, (90, 160, 3), dtype=np.uint8), 7) is None
    assert check(np.zeros((90, 160, 3), np.uint8), 8) == "dark"


def test_file_times(tmp_path):
    path = str(tmp_path / "v.mp4")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for i in range(100):
        w.write(np.full((48, 64, 3), 40 + i, np.uint8))
    w.release()
    start = datetime(2026, 11, 18, 15, 0, 54, tzinfo=PK)
    times = [t.time - start.timestamp() for t in FileVideo(path, start, fps=5)]
    assert len(times) == 20 and times[0] == pytest.approx(0) and times[-1] == pytest.approx(3.8, abs=0.05)


def test_heads_are_blurred():
    frame = np.random.default_rng(1).integers(0, 255, (200, 200, 3), dtype=np.uint8)
    before = frame.copy()
    joints = [(0.5, 0.2, 0.9)] * 5 + [(0.4, 0.35, 0.9), (0.6, 0.35, 0.9)] + [(0, 0, 0)] * 10
    blur_heads(frame, [Person(1, 0.9, (0.3, 0.1, 0.7, 0.9), joints)])
    assert frame[30:50, 90:110].std() < before[30:50, 90:110].std() / 2
    assert (frame[150:] == before[150:]).all()


def test_live_camera_reconnects():
    ok, jpg = cv2.imencode(".jpg", np.random.default_rng(2).integers(0, 255, (120, 160, 3), dtype=np.uint8))

    class Camera(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.end_headers()
            import time
            try:
                for _ in range(40):  # then the camera drops the connection
                    self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg) + jpg.tobytes() + b"\r\n")
                    time.sleep(0.04)
            except OSError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Camera)
    Thread(target=server.serve_forever, daemon=True).start()
    live = LiveVideo(f"http://127.0.0.1:{server.server_port}/video.mjpg", fps=5, max_seconds=12, stale_seconds=1)
    ticks = list(live)
    server.shutdown()
    assert live.reconnects >= 1
    assert sum(t.frame is not None for t in ticks) >= 5
    assert all(t.time > 1.7e9 for t in ticks)  # real clock, not 1970


def test_evaluation_matching():
    labels = [("away", "WS-01", 29, 70), ("idle", "WS-02", 10, 40)]
    alerts = [("away", "WS-01", 31, 72), ("away", "WS-02", 10, 40)]
    good, found = compare(alerts, labels, 10, 0.5)
    assert good == {0} and found == {0}
