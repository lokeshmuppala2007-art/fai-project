"""Stochastic occupant simulator with daily routines and personal preferences."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class OccupantState:
    occupant_id: str
    name: str
    role: str
    preferred_temp_c: float
    consent_tracking: bool
    consent_analytics: bool
    wearable_equipped: bool
    routine: dict[str, Any]
    at_home: bool = True
    room: str = "Living Room"
    activity: str = "relaxing"
    fall_detected: bool = False
    heart_rate_bpm: int = 72
    inactivity_ticks: int = 0


class OccupantSimulator:
    """Simulates 1-4 household members following stochastic daily schedules."""

    def __init__(self, occupant_specs: list[dict[str, Any]]) -> None:
        self._specs = list(occupant_specs)
        self.occupants: dict[str, OccupantState] = {}
        self.reset()

    def reset(self) -> None:
        self.occupants = {}
        for spec in self._specs:
            self.occupants[spec["id"]] = OccupantState(
                occupant_id=spec["id"],
                name=spec["name"],
                role=spec.get("role", "adult"),
                preferred_temp_c=float(spec.get("preferred_temp_c", 23.0)),
                consent_tracking=bool(spec.get("consent_tracking", True)),
                consent_analytics=bool(spec.get("consent_analytics", True)),
                wearable_equipped=bool(spec.get("wearable_equipped", False)),
                routine=dict(spec.get("routine", {})),
                at_home=True,
                room="Bedroom 1" if spec["id"] == "asha" else ("Bedroom 2" if spec["id"] == "ravi" else "Bedroom 1"),
                activity="sleeping",
            )

    def step(
        self,
        hour: int,
        is_weekend: bool,
        rng: np.random.Generator,
        forced_fall_id: str | None = None,
    ) -> None:
        """Update each occupant's location, presence, activity, and vitals."""
        for occ_id, occ in self.occupants.items():
            wake = int(occ.routine.get("wake_hour", 7))
            leave = occ.routine.get("leave_hour")
            ret = occ.routine.get("return_hour")
            sleep = int(occ.routine.get("sleep_hour", 23))

            if forced_fall_id == occ_id:
                occ.fall_detected = True
                occ.activity = "fallen"
                occ.heart_rate_bpm = int(rng.integers(105, 130))
                occ.inactivity_ticks += 1
                continue

            if occ.fall_detected:
                # Remains fallen until cleared by external intervention
                occ.inactivity_ticks += 1
                occ.heart_rate_bpm = int(rng.integers(100, 125))
                continue

            # Determine home presence (on weekdays working adults may leave)
            if leave is not None and ret is not None and not is_weekend:
                leave_h = int(leave)
                ret_h = int(ret)
                if leave_h <= hour < ret_h:
                    occ.at_home = rng.random() < 0.05  # occasional WFH
                else:
                    occ.at_home = True
            elif is_weekend and leave is not None and 11 <= hour <= 15:
                occ.at_home = rng.random() < 0.70
            else:
                occ.at_home = True

            if not occ.at_home:
                occ.room = "Away"
                occ.activity = "away"
                occ.inactivity_ticks = 0
                occ.heart_rate_bpm = int(rng.integers(72, 92))
                continue

            # Home activity transitions
            prev_room = occ.room
            if hour >= sleep or hour < wake:
                occ.activity = "sleeping"
                occ.room = "Bedroom 2" if occ_id == "ravi" else "Bedroom 1"
                occ.heart_rate_bpm = int(rng.integers(56, 68))
                occ.inactivity_ticks += 1
            elif hour in {7, 8, 12, 13, 19, 20}:
                if rng.random() < 0.55:
                    occ.activity = "cooking" if hour in {7, 12, 19} else "dining"
                    occ.room = "Kitchen"
                elif rng.random() < 0.25:
                    occ.activity = "bathroom"
                    occ.room = "Bathroom"
                else:
                    occ.activity = "relaxing"
                    occ.room = "Living Room"
                occ.heart_rate_bpm = int(rng.integers(70, 88))
                occ.inactivity_ticks = 0 if occ.room != prev_room else occ.inactivity_ticks
            elif hour in {20, 21, 22}:
                if rng.random() < 0.65:
                    occ.activity = "watching_tv"
                    occ.room = "Living Room"
                else:
                    occ.activity = "relaxing"
                    occ.room = "Bedroom 2" if occ_id == "ravi" else "Bedroom 1"
                occ.heart_rate_bpm = int(rng.integers(65, 80))
                occ.inactivity_ticks = 0
            else:
                p = rng.random()
                if p < 0.45:
                    occ.activity = "relaxing"
                    occ.room = "Living Room"
                elif p < 0.65:
                    occ.activity = "gardening" if hour in {6, 7, 17, 18} else "reading"
                    occ.room = "Balcony/Garden" if occ.activity == "gardening" else "Bedroom 1"
                elif p < 0.80:
                    occ.activity = "cooking"
                    occ.room = "Kitchen"
                elif p < 0.90:
                    occ.activity = "bathroom"
                    occ.room = "Bathroom"
                else:
                    occ.activity = "resting"
                    occ.room = "Bedroom 2" if occ_id == "ravi" else "Bedroom 1"
                occ.heart_rate_bpm = int(rng.integers(66, 86))
                occ.inactivity_ticks = 0

    def room_occupancy(self, rooms: list[str]) -> dict[str, bool]:
        present = {r: False for r in rooms}
        for occ in self.occupants.values():
            if occ.at_home and occ.room in present:
                present[occ.room] = True
        return present

    def any_home(self) -> bool:
        return any(occ.at_home for occ in self.occupants.values())

    def present_occupants(self) -> list[OccupantState]:
        return [occ for occ in self.occupants.values() if occ.at_home]

    def summary(self) -> dict[str, dict[str, Any]]:
        return {
            occ_id: {
                "name": occ.name,
                "role": occ.role,
                "at_home": occ.at_home,
                "room": occ.room,
                "activity": occ.activity,
                "preferred_temp_c": occ.preferred_temp_c,
                "fall_detected": occ.fall_detected,
                "heart_rate_bpm": occ.heart_rate_bpm,
                "inactivity_ticks": occ.inactivity_ticks,
                "consent_tracking": occ.consent_tracking,
            }
            for occ_id, occ in self.occupants.items()
        }
