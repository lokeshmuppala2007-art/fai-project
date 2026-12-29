"""
Module VI (Knowledge Representation & Reasoning) - Discrete Event Calculus.

Implements:
  (a) Syllabus Module VI: Events (Happens, Initiates, Terminates, Holds, Clipped).
  (b) Plain idea: Actions and occurrences are modeled as time-stamped events (`Happens(e, t)`).
      A fluent (like `On(oven_stove)`) holds at time `t` iff an earlier event initiated it and no
      terminating event clipped it in the interval (t1, t]—enabling temporal queries such as
      "Was the stove on at 18:05?".
  (c) Complexity: O(|events|) linear scan per temporal query.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EventRecord:
    time_min: int      # minutes since midnight (e.g., 18:05 = 1085)
    event_type: str    # TurnOn, TurnOff, DoorOpened, DoorClosed, PowerCut, PowerRestored
    target: str        # device or door id
    actor: str = "system"

    @property
    def time_hhmm(self) -> str:
        return f"{self.time_min // 60:02d}:{self.time_min % 60:02d}"


class EventCalculusEngine:
    """Discrete Event Calculus for temporal smart-home fluent queries."""

    # Map event_type -> (initiates_fluent_prefix, terminates_fluent_prefix)
    EVENT_EFFECTS = {
        "TurnOn": ("On", "Off"),
        "TurnOff": ("Off", "On"),
        "DoorOpened": ("Open", "Closed"),
        "DoorClosed": ("Closed", "Open"),
        "Lock": ("Locked", "Unlocked"),
        "Unlock": ("Unlocked", "Locked"),
        "PowerCut": ("PowerOutage", "GridPower"),
        "PowerRestored": ("GridPower", "PowerOutage"),
    }

    def __init__(self, default_true_fluents: set[str] | None = None) -> None:
        self.events: list[EventRecord] = []
        self.default_true = set(default_true_fluents or {"GridPower"})

    def happens(self, event_type: str, target: str, time_min: int, actor: str = "system") -> None:
        self.events.append(EventRecord(time_min=time_min, event_type=event_type, target=target, actor=actor))
        self.events.sort(key=lambda e: e.time_min)

    def initiates(self, ev: EventRecord, fluent: str) -> bool:
        init_prefix, _ = self.EVENT_EFFECTS.get(ev.event_type, ("", ""))
        return fluent == f"{init_prefix}({ev.target})"

    def terminates(self, ev: EventRecord, fluent: str) -> bool:
        _, term_prefix = self.EVENT_EFFECTS.get(ev.event_type, ("", ""))
        return fluent == f"{term_prefix}({ev.target})"

    def clipped(self, t1: int, fluent: str, t2: int) -> bool:
        """True if any event in (t1, t2] terminates `fluent`."""
        return any(
            t1 < ev.time_min <= t2 and self.terminates(ev, fluent)
            for ev in self.events
        )

    def holds_at(self, fluent: str, time_min: int) -> tuple[bool, list[str]]:
        """Evaluate `Holds(fluent, time_min)` and return justification trace."""
        # Check latest initiating event <= time_min
        initiating = [
            ev for ev in self.events
            if ev.time_min <= time_min and self.initiates(ev, fluent)
        ]
        if initiating:
            last_init = initiating[-1]
            if not self.clipped(last_init.time_min, fluent, time_min):
                return True, [
                    f"Happens({last_init.event_type}({last_init.target}), {last_init.time_hhmm})",
                    f"Initiates(..., {fluent}) and ~Clipped({last_init.time_hhmm}, {fluent}, {time_min // 60:02d}:{time_min % 60:02d})",
                ]
            clip_evs = [
                ev for ev in self.events
                if last_init.time_min < ev.time_min <= time_min and self.terminates(ev, fluent)
            ]
            c = clip_evs[0]
            return False, [
                f"Initiated at {last_init.time_hhmm}, but Clipped by {c.event_type}({c.target}) at {c.time_hhmm}.",
            ]

        if fluent in self.default_true and not self.clipped(-1, fluent, time_min):
            return True, [f"Initially({fluent}) and ~Clipped(00:00, {fluent}, {time_min // 60:02d}:{time_min % 60:02d})"]

        return False, [f"No unclipped initiation for {fluent} before {time_min // 60:02d}:{time_min % 60:02d}."]


def parse_hhmm(hhmm: str) -> int:
    h, m = hhmm.strip().split(":")
    return int(h) * 60 + int(m)


def build_sample_home_timeline() -> EventCalculusEngine:
    """Create a realistic daily event timeline (e.g. stove turned on at 17:50, off at 18:20)."""
    ec = EventCalculusEngine()
    ec.happens("DoorOpened", "front_door", parse_hhmm("08:15"), actor="ravi")
    ec.happens("DoorClosed", "front_door", parse_hhmm("08:16"), actor="ravi")
    ec.happens("PowerCut", "house", parse_hhmm("14:00"), actor="grid")
    ec.happens("PowerRestored", "house", parse_hhmm("14:25"), actor="grid")
    ec.happens("TurnOn", "oven_stove", parse_hhmm("17:50"), actor="asha")
    ec.happens("TurnOff", "oven_stove", parse_hhmm("18:20"), actor="asha")
    ec.happens("TurnOn", "tv_living", parse_hhmm("20:00"), actor="asha")
    return ec
