import math

import pytest

from staffviz.pilots.workstation.rules import Rules, Station, StationConfig
from staffviz.platform.people import Person

AREA = [(0.4, 0.4), (0.6, 0.4), (0.6, 0.8), (0.4, 0.8)]
DESK = [(0.3, 0.3), (0.7, 0.3), (0.7, 0.5), (0.3, 0.5)]
FPS = 5


def person(x=0.5, y=0.6, track=1, move=0.0, t=0.0, joints=True):
    """Someone with hips at (x, y). `move` = how far the hands travel, in torso lengths."""
    torso = 0.2
    swing = move * torso / 2 * math.sin(2 * math.pi * t / 1.5)
    pts = [(0.0, 0.0, 0.0)] * 17
    if joints:
        place = {0: (0, -0.28), 5: (-0.03, -torso), 6: (0.03, -torso), 7: (-0.05, -0.12), 8: (0.05, -0.12),
                 9: (-0.03, -0.15), 10: (0.03, -0.15), 11: (-0.02, 0), 12: (0.02, 0)}
        for i, (dx, dy) in place.items():
            pts[i] = (x + dx, y + dy + (swing if i in (9, 10) else 0), 0.9)
    return Person(track, 0.9, (x - 0.07, y - 0.35, x + 0.07, y + 0.15), pts)


class Sim:
    def __init__(self, rules=None, **station):
        values = dict(idle_seconds=20, away_seconds=15, cooldown_seconds=0)
        values.update(rules or {})
        self.station = Station(StationConfig("WS", "WS", AREA, DESK, **station), Rules.from_config(values))
        self.t = 1000.0
        self.events = []

    def run(self, seconds, people=lambda t: [], **kw):
        for _ in range(int(seconds * FPS)):
            self.events += self.station.update(self.t, people(self.t), **kw)
            self.t += 1 / FPS
        return self

    def raised(self):
        return list({id(e): e for e in self.events}.values())


def working(t):
    return [person(move=0.6, t=t)]


def still(t):
    return [person(t=t)]


def test_working_raises_nothing():
    assert Sim().run(120, working).raised() == []


def test_idle_is_raised_and_ends_when_work_resumes():
    sim = Sim().run(20, working).run(30, still).run(10, working)
    (e,) = sim.raised()
    assert e.type == "idle_candidate" and e.end_reason == "work_seen"
    assert e.started == pytest.approx(1020, abs=4)
    assert e.ended == pytest.approx(1050, abs=4)


def test_short_pause_is_not_idle():
    assert Sim().run(20, working).run(12, still).run(20, working).raised() == []


def test_one_twitch_does_not_hide_idle():
    sim = Sim().run(10, working).run(9, still)
    sim.run(0.4, lambda t: [person(move=0.6, t=t)]).run(18, still)
    assert [e.type for e in sim.raised()] == ["idle_candidate"]


def test_away_counts_from_the_last_sighting_without_extra_delay():
    sim = Sim().run(20, working).run(40).run(20, working)
    (e,) = sim.raised()
    assert e.type == "away_candidate" and e.end_reason == "operator_back"
    assert e.started == pytest.approx(1020, abs=0.5)
    assert e.raised == pytest.approx(1035, abs=0.5)
    assert e.ended == pytest.approx(1060, abs=0.5)


def test_passer_by_does_not_stop_the_away_clock():
    sim = Sim().run(10, working).run(8).run(2, lambda t: [person(track=9, move=0.5, t=t)]).run(10)
    assert [e.type for e in sim.raised()] == ["away_candidate"]


def test_camera_loss_is_unclear_not_away():
    sim = Sim().run(20, working).run(120, camera_problem="no_signal")
    assert sim.station.state == "unclear" and sim.raised() == []


def test_blocked_view_is_unclear_not_away():
    def in_front(t):
        big = person(x=0.5, y=0.95, track=5, joints=False)
        big.box = (0.3, 0.2, 0.7, 1.0)
        big.joints = [(0, 0, 0)] * 11 + [(0.48, 0.95, 0.9), (0.52, 0.95, 0.9)] + [(0, 0, 0)] * 4
        return [big]

    sim = Sim().run(20, working).run(60, in_front)
    assert sim.station.state == "unclear" and sim.raised() == []


def test_machine_fault_suppresses_idle():
    sim = Sim(needs_machine=True).run(60, still, machine="fault")
    assert sim.station.state == "machine_wait" and sim.raised() == []


def test_missing_machine_signal_is_unclear():
    sim = Sim(needs_machine=True).run(60, still, machine=None)
    assert sim.station.state == "unclear" and sim.raised() == []


def test_machine_ready_allows_idle():
    assert [e.type for e in Sim(needs_machine=True).run(40, still, machine="ready").raised()] == ["idle_candidate"]


def test_break_ends_the_alert_and_raises_nothing():
    sim = Sim().run(40, still).run(60, still, working_time=False)
    (e,) = sim.raised()
    assert e.end_reason == "outside_working_time" and sim.station.state == "off"


def test_two_operators_are_judged_separately():
    def both(t):
        return [person(x=0.44, track=1, move=0.6, t=t), person(x=0.56, track=2, t=t)]

    (e,) = Sim(max_operators=2).run(40, both).raised()
    assert e.type == "idle_candidate" and e.operator == "B"


def test_one_of_two_leaving_is_not_away():
    sim = Sim(max_operators=2)
    sim.run(20, lambda t: [person(x=0.44, track=1, move=0.6, t=t), person(x=0.56, track=2, move=0.6, t=t)])
    sim.run(60, lambda t: [person(x=0.44, track=1, move=0.6, t=t)])
    assert sim.raised() == []


def test_swapped_tracker_number_keeps_the_idle_clock():
    sim = Sim().run(10, still)
    sim.run(20, lambda t: [person(track=77, t=t)])
    assert [e.type for e in sim.raised()] == ["idle_candidate"]


def test_no_pose_is_unclear():
    sim = Sim().run(60, lambda t: [person(joints=False)])
    assert sim.station.state == "unclear" and sim.raised() == []


def test_repeat_inside_cooldown_is_kept_but_not_notified():
    sim = Sim({"cooldown_seconds": 300}).run(10, working)
    for _ in range(2):
        sim.run(20).run(10, working)
    assert [e.notify for e in sim.raised()] == [True, False]


def test_frame_rate_does_not_change_the_result():
    def spread(fps):
        s = Station(StationConfig("WS", "WS", AREA), Rules())
        for i in range(8 * fps):
            s.update(i / fps, [person(move=0.6, t=i / fps)])
        return s.operators[0].movement

    assert spread(4) == pytest.approx(spread(25), rel=0.35)


def test_wrong_setting_is_refused():
    with pytest.raises(ValueError):
        Rules.from_config({"idel_seconds": 5})
