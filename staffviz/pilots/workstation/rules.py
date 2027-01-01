"""Pilot 1 rules: when does a station become an idle or away candidate?

Pure logic, no camera or model code, so every rule can be tested on its own.

An alert here is a candidate for a supervisor to review, never a finding about a
worker. Whatever cannot be seen clearly is "unclear" and raises nothing.
"""

from __future__ import annotations

import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

from staffviz.platform.geometry import Point, bounds, covered, in_polygon, scale_polygon
from staffviz.platform.people import (
    L_HIP, L_SHOULDER, L_WRIST, R_HIP, R_SHOULDER, R_WRIST, UPPER_BODY, Person,
)

RULE_VERSION = "workstation-1"
_EVENT_SPACE = uuid.UUID("6f0b6f0a-5d0e-4c55-9d0c-9a1c6f1c7b11")

MACHINE_WAITING = {"wait", "fault", "stopped"}
MACHINE_READY = {"ready", "running"}


@dataclass
class Rules:
    idle_seconds: float = 180
    away_seconds: float = 300
    cooldown_seconds: float = 120  # a repeat within this time is recorded but not notified
    arrive_seconds: float = 5  # stay this long to count as the operator; ignores passers-by
    lost_seconds: float = 4  # tolerate short detection gaps and people walking in front
    resume_seconds: float = 1  # visible work must last this long to end "idle"; one twitch does not
    unclear_reset_seconds: float = 30  # too long without a clear view: start counting again
    movement_window_seconds: float = 2
    movement_min: float = 0.12  # joint travel in the window, in torso lengths
    hand_movement_min: float = 0.06  # smaller movement is enough when a hand is on the work area
    joint_confidence: float = 0.4
    exit_buffer: float = 1.15  # an operator may lean this far out of the station area
    blocked_share: float = 0.6  # a person in front hiding this much of the area = no clear view

    @classmethod
    def from_config(cls, values: Optional[dict]) -> "Rules":
        values = values or {}
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"rules mein anjaan setting: {', '.join(sorted(unknown))}")
        rules = cls(**{k: float(v) for k, v in values.items()})
        if rules.lost_seconds >= min(rules.away_seconds, rules.idle_seconds):
            raise ValueError("lost_seconds idle_seconds aur away_seconds se kam hona chahiye")
        return rules


@dataclass
class StationConfig:
    id: str
    name: str
    area: List[Point]  # where the operator's hips are while working here
    work_area: Optional[List[Point]] = None  # desk or bench top, where the hands work
    max_operators: int = 1
    needs_machine: bool = False  # True: without a machine signal, "no movement" stays unclear


@dataclass
class Event:
    type: str  # idle_candidate | away_candidate
    station_id: str
    operator: Optional[str]  # A or B: a place at the station, not a person
    started: float
    raised: float
    confidence: float
    reason: str
    notify: bool
    ended: Optional[float] = None
    end_reason: Optional[str] = None
    evidence: List[str] = field(default_factory=list)

    @property
    def id(self) -> str:
        """Same station, type and start give the same id, so a retry is never a duplicate."""
        key = f"{self.station_id}|{self.type}|{self.operator}|{self.started:.1f}"
        return str(uuid.uuid5(_EVENT_SPACE, key))


@dataclass
class _Operator:
    label: str
    person: Person
    first_seen: float
    last_seen: float
    confirmed: bool = False
    joints: Deque[Tuple[float, Person]] = field(default_factory=deque)
    activity: str = "unclear"  # working | still | machine_wait | unclear
    movement: Optional[float] = None
    still_since: Optional[float] = None
    still_for: float = 0.0
    work_run: float = 0.0
    unclear_for: float = 0.0
    hidden_for: float = 0.0
    seen_conf: List[float] = field(default_factory=lambda: [0.0, 0])
    event: Optional[Event] = None

    def restart_still(self) -> None:
        self.still_since, self.still_for = None, 0.0
        self.seen_conf = [0.0, 0]


def _spread(values: Sequence[float]) -> float:
    """Range without the most extreme samples, so one bad joint reading is not movement."""
    ordered = sorted(values)
    cut = max(1, len(ordered) // 8)
    ordered = ordered[cut:-cut]
    return ordered[-1] - ordered[0]


def movement_of(history: Sequence[Tuple[float, Person]], min_conf: float, aspect: float) -> Dict[int, float]:
    """Travel of each upper-body joint over the window, in torso lengths.

    Measured against the person's own size and over real time, so distance from the
    camera and frames per second do not change the result.
    """
    sizes = []
    for _, person in history:
        shoulders = [p for p in (person.joint(L_SHOULDER, min_conf), person.joint(R_SHOULDER, min_conf)) if p]
        hips = [p for p in (person.joint(L_HIP, min_conf), person.joint(R_HIP, min_conf)) if p]
        height = person.box[3] - person.box[1]
        torso = 0.0
        if shoulders and hips:
            dx = (sum(p[0] for p in shoulders) / len(shoulders) - sum(p[0] for p in hips) / len(hips)) * aspect
            dy = sum(p[1] for p in shoulders) / len(shoulders) - sum(p[1] for p in hips) / len(hips)
            torso = (dx * dx + dy * dy) ** 0.5
        sizes.append(max(torso, 0.3 * height))
    size = sorted(sizes)[len(sizes) // 2]
    out: Dict[int, float] = {}
    if size <= 0:
        return out
    for index in UPPER_BODY:
        points = [p for p in (person.joint(index, min_conf) for _, person in history) if p]
        if len(points) < max(5, 0.5 * len(history)):
            continue
        dx = _spread([p[0] for p in points]) * aspect
        dy = _spread([p[1] for p in points])
        out[index] = (dx * dx + dy * dy) ** 0.5 / size
    return out


class Station:
    def __init__(self, config: StationConfig, rules: Rules, aspect: float = 16 / 9):
        self.config, self.rules, self.aspect = config, rules, aspect
        self.leave_area = scale_polygon(config.area, rules.exit_buffer)
        self.operators: List[_Operator] = []
        self.state = "unclear"
        self.now: Optional[float] = None
        self.empty_since: Optional[float] = None
        self.empty_for = 0.0
        self.unclear_for = 0.0
        self.away: Optional[Event] = None
        self._last_raised: Dict[Tuple[str, Optional[str]], float] = {}

    # ---------------------------------------------------------------- one tick
    def update(
        self,
        now: float,
        people: Sequence[Person],
        camera_problem: Optional[str] = None,
        machine: Optional[str] = None,
        working_time: bool = True,
    ) -> List[Event]:
        """Returns events that were just raised or just ended (`ended` is set)."""
        step = 0.0 if self.now is None else min(max(0.0, now - self.now), 2.0)
        self.now = now

        if not working_time:
            changed = self._reset(now, "outside_working_time")
            self.state = "off"
            return changed
        if camera_problem:
            self.state = "unclear"
            return self._no_view(now, step, f"camera_{camera_problem}")

        changed = self._follow_operators(now, step, people)
        present = [op for op in self.operators if op.confirmed]
        if present:
            self.unclear_for = 0.0
            self.empty_since, self.empty_for = None, 0.0
            if self.away:
                changed.append(self._end(self.away, min(op.first_seen for op in present), "operator_back"))
                self.away = None
            for op in present:
                changed += self._judge(op, now, step, machine)
            self.state = self._summary(present)
            return changed

        if self._blocked(people):
            self.state = "unclear"
            return changed + self._no_view(now, step, "view_blocked")

        self.unclear_for = 0.0
        if self.empty_since is None:
            self.empty_since = now
        self.empty_for += step
        # Someone just stepped in: not the operator yet, but not simply "empty" either.
        self.state = "away" if self.away else "unclear" if self.operators else "empty"
        if not self.away and self.empty_for >= self.rules.away_seconds:
            seen = min(1.0, self.empty_for / max(now - self.empty_since, 1e-6))
            self.away = self._raise("away_candidate", None, self.empty_since, now, seen, "no_operator_in_area")
            self.state = "away"
            changed.append(self.away)
        return changed

    def finish(self, now: float) -> List[Event]:
        """The run is over: end whatever is still open."""
        return self._reset(now, "run_ended")

    # ------------------------------------------------------------ who is here?
    def _follow_operators(self, now: float, step: float, people: Sequence[Person]) -> List[Event]:
        changed: List[Event] = []
        rules = self.rules
        free = list(people)
        blocked = self._blocked(people)
        for op in sorted(self.operators, key=lambda o: not o.confirmed):
            match = self._match(op, free, now - op.last_seen)
            if match is None:
                if blocked and op.confirmed and op.hidden_for < rules.unclear_reset_seconds:
                    op.hidden_for += step  # someone stands in front: not proof that the operator left
                    op.last_seen += step
                    op.joints.clear()
                    op.joints.append((now, op.person))
                    op.activity = "unclear"
                continue
            free.remove(match)
            op.hidden_for = 0.0
            before, after = op.person.anchor(rules.joint_confidence), match.anchor(rules.joint_confidence)
            jump = (((after[0] - before[0]) * self.aspect) ** 2 + (after[1] - before[1]) ** 2) ** 0.5
            if jump > 0.2 * (match.box[3] - match.box[1]):
                op.joints.clear()  # a tracking jump, not movement
            op.person, op.last_seen = match, now
            op.joints.append((now, match))
            while now - op.joints[0][0] > rules.movement_window_seconds:
                op.joints.popleft()
            if not op.confirmed and now - op.first_seen >= rules.arrive_seconds:
                op.confirmed = True

        for op in [o for o in self.operators if now - o.last_seen > (rules.lost_seconds if o.confirmed else 1.0)]:
            self.operators.remove(op)
            if op.event:
                changed.append(self._end(op.event, op.last_seen, "operator_left"))
            if op.confirmed and not any(o.confirmed for o in self.operators):
                # Count from the moment the operator was last seen, not from when we gave up looking.
                self.empty_since, self.empty_for = op.last_seen, now - op.last_seen

        for person in free:
            if len(self.operators) >= self.config.max_operators + 2:
                break
            if in_polygon(*person.anchor(rules.joint_confidence), self.config.area):
                self.operators.append(_Operator("?", person, now, now, joints=deque([(now, person)])))
        for op in self.operators:
            if op.confirmed and op.label == "?":
                used = {o.label for o in self.operators}
                spare = [c for c in "AB"[: self.config.max_operators] if c not in used]
                if spare:
                    op.label = spare[0]
                else:
                    op.confirmed = False  # every place is taken; keep them waiting
        return changed

    def _match(self, op: _Operator, people: Sequence[Person], gap: float) -> Optional[Person]:
        """The person nearest to where the operator was.

        Tracker numbers get swapped when people cross, so a number is only a hint;
        the place decides.
        """
        conf = self.rules.joint_confidence
        x, y = op.person.anchor(conf)
        height = max(op.person.box[3] - op.person.box[1], 0.05)
        reach = 0.35 * (1 + min(gap, 2.0))
        best, best_cost = None, None
        for person in people:
            px, py = person.anchor(conf)
            same = person.track_id >= 0 and person.track_id == op.person.track_id
            if not in_polygon(px, py, self.leave_area if same else self.config.area):
                continue
            far = (((px - x) * self.aspect) ** 2 + (py - y) ** 2) ** 0.5 / height
            cost = far - (0.1 if same else 0.0)
            if far <= reach and (best_cost is None or cost < best_cost):
                best, best_cost = person, cost
        return best

    def _blocked(self, people: Sequence[Person]) -> bool:
        """Is someone who does not work here standing in front of the area?"""
        target, conf = bounds(self.config.area), self.rules.joint_confidence
        return any(
            covered(target, p.box) >= self.rules.blocked_share and not in_polygon(*p.anchor(conf), self.config.area)
            for p in people
        )

    # ------------------------------------------------------- working or not?
    def _judge(self, op: _Operator, now: float, step: float, machine: Optional[str]) -> List[Event]:
        if op.last_seen < now or op.hidden_for > 0:
            return []  # short gap: keep the last answer and stop the clock
        rules = self.rules
        moving = self._is_moving(op, now)

        if moving:
            op.activity, op.unclear_for = "working", 0.0
            op.work_run += step
            # One movement stays in the window for its whole length, so subtract that.
            if op.work_run >= rules.movement_window_seconds + rules.resume_seconds:
                began = now - op.work_run
                op.restart_still()
                if op.event:
                    ended, op.event = self._end(op.event, began, "work_seen"), None
                    return [ended]
            return []
        op.work_run = 0.0

        if moving is not None and machine in MACHINE_WAITING:
            op.activity, op.unclear_for = "machine_wait", 0.0
            op.restart_still()
            if op.event:
                ended, op.event = self._end(op.event, now, "machine_wait"), None
                return [ended]
            return []

        if moving is None or (self.config.needs_machine and machine not in MACHINE_READY):
            op.activity = "unclear"
            op.unclear_for += step
            if op.unclear_for >= rules.unclear_reset_seconds:
                op.restart_still()
                if op.event:
                    ended, op.event = self._end(op.event, now, "view_unclear"), None
                    return [ended]
            return []

        op.activity, op.unclear_for = "still", 0.0
        if op.still_since is None:
            op.still_since = now
        op.still_for += step
        op.seen_conf[0] += op.person.confidence
        op.seen_conf[1] += 1
        if op.event is None and op.still_for >= rules.idle_seconds:
            confidence = op.seen_conf[0] / op.seen_conf[1]
            op.event = self._raise("idle_candidate", op.label, op.still_since, now, confidence, "no_visible_work")
            return [op.event]
        return []

    def _is_moving(self, op: _Operator, now: float) -> Optional[bool]:
        rules = self.rules
        if now - op.joints[0][0] < 0.6 * rules.movement_window_seconds:
            return None
        joints = movement_of(op.joints, rules.joint_confidence, self.aspect)
        if len(joints) < 2:
            op.movement = None
            return None
        top = sorted(joints.values(), reverse=True)[:2]
        op.movement = sum(top) / 2
        if op.movement >= rules.movement_min:
            return True
        if self.config.work_area:
            for wrist in (L_WRIST, R_WRIST):
                at = op.person.joint(wrist, rules.joint_confidence)
                if at and joints.get(wrist, 0.0) >= rules.hand_movement_min and in_polygon(*at, self.config.work_area):
                    return True
        return False

    @staticmethod
    def _summary(present: Sequence[_Operator]) -> str:
        if any(op.event for op in present):
            return "idle"
        activities = {op.activity for op in present}
        for name in ("working", "still", "machine_wait"):
            if name in activities:
                return name
        return "unclear"

    # ------------------------------------------------------------------ events
    def _raise(self, kind, operator, started, now, confidence, reason) -> Event:
        key = (kind, operator)
        last = self._last_raised.get(key)
        notify = last is None or now - last >= self.rules.cooldown_seconds
        if notify:
            self._last_raised[key] = now
        return Event(kind, self.config.id, operator, started, now, round(confidence, 3), reason, notify)

    @staticmethod
    def _end(event: Event, at: float, reason: str) -> Event:
        event.ended, event.end_reason = max(at, event.started), reason
        return event

    def _no_view(self, now: float, step: float, reason: str) -> List[Event]:
        """Stop the clocks. After a long time without a view, start over."""
        self.unclear_for += step
        if self.unclear_for >= self.rules.unclear_reset_seconds:
            return self._reset(now, reason)
        if reason.startswith("camera_"):
            for op in self.operators:  # nobody left just because the picture did
                op.last_seen += step
                op.joints.clear()
                op.joints.append((now, op.person))
        return []

    def _reset(self, now: float, reason: str) -> List[Event]:
        ended = [self._end(op.event, now, reason) for op in self.operators if op.event]
        if self.away:
            ended.append(self._end(self.away, now, reason))
        self.operators, self.away = [], None
        self.empty_since, self.empty_for = None, 0.0
        return ended
