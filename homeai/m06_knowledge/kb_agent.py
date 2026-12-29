"""
Module VI (Knowledge Representation & Reasoning) - Generic Knowledge-Based Agent.

Implements:
  (a) Syllabus Module VI: A Knowledge-Based Agent (AIMA KB-AGENT program with TELL/ASK loop).
  (b) Plain idea: On every time step `t`, the agent converts its sensor percept into logical
      sentences (`MAKE-PERCEPT-SENTENCE`), TELLs the KB, ASKs the KB which action is implied,
      TELLs the KB what action was chosen (`MAKE-ACTION-SENTENCE`), and returns CandidateActions.
  (c) Complexity: O(|KB| * |rules|) per tick using Module V Horn inference.
"""

from __future__ import annotations

from typing import Any

from homeai.core.types import CandidateAction, Percept
from homeai.m01_agents.agents import BaseHomeAgent
from homeai.m05_logic.fol import FOLKB
from homeai.m05_logic.safety_rules import BASE_SAFETY_RULES_AND_FACTS, _normalize_room_sym


class KnowledgeBasedAgent(BaseHomeAgent):
    """AIMA-style TELL/ASK Knowledge-Based Agent backed by Module V FOLKB."""

    name = "Knowledge-Based Agent"
    agent_type = "knowledge_based"

    def __init__(self, initial_rules: list[str] | None = None) -> None:
        self.t = 0
        self.base_rules = list(BASE_SAFETY_RULES_AND_FACTS) + [
            "Dark(r) & Occupied(r) ==> NeedsLight(r)",
            "GasLeak(Kitchen) ==> ShouldClose(gas_valve)",
            "GasLeak(Kitchen) & On(oven_stove) ==> ShouldTurnOff(oven_stove)",
            "FireRisk(r) ==> ShouldAlert(r)",
        ] + list(initial_rules or [])
        self.kb = FOLKB(self.base_rules)
        self.action_history: list[tuple[int, str]] = []

    def reset(self) -> None:
        self.t = 0
        self.kb = FOLKB(self.base_rules)
        self.action_history.clear()

    def make_percept_sentence(self, percept: Percept, t: int) -> list[str]:
        sentences: list[str] = []
        for room_name, s in percept.room_sensors.items():
            rsym = _normalize_room_sym(room_name)
            if s.get("motion", False):
                sentences.append(f"OccupiedAt({rsym}, T{t})")
                sentences.append(f"Occupied({rsym})")
            if s.get("lux", 200.0) < 140.0:
                sentences.append(f"DarkAt({rsym}, T{t})")
                sentences.append(f"Dark({rsym})")
            if s.get("gas_level", 0.0) > 0.35:
                sentences.append(f"GasLeak({rsym})")
            if s.get("smoke_level", 0.0) > 0.35:
                sentences.append(f"Smoke({rsym})")
        for dev_id, d in percept.device_states.items():
            if d.get("state") in {"on", "open"}:
                sentences.append(f"On({dev_id})")
        return sentences

    def make_action_query(self) -> list[tuple[str, str]]:
        return [
            ("NeedsLight(r)", "turn_on_light"),
            ("ShouldTurnOff(d)", "turn_off_device"),
            ("ShouldClose(d)", "close_valve"),
        ]

    def make_action_sentence(self, action_desc: str, t: int) -> str:
        return f"Executed({action_desc}, T{t})"

    def act(self, percept: Percept) -> list[CandidateAction]:
        # Build step KB with current percept facts + base rules
        step_kb = FOLKB(self.base_rules)
        for sent in self.make_percept_sentence(percept, self.t):
            step_kb.tell(sent)
            self.kb.tell(sent)

        actions: list[CandidateAction] = []
        room_to_light = {
            "LivingRoom": "light_living",
            "Kitchen": "light_kitchen",
            "Bedroom1": "light_bed1",
            "Bedroom2": "light_bed2",
            "Bathroom": "light_bath",
            "Hallway": "light_hall",
            "BalconyGarden": "light_garden",
        }

        # ASK KB: NeedsLight(r)
        ans_light, _ = step_kb.ask_bc("NeedsLight(r)")
        for sub in ans_light:
            rsym = str(next(iter(sub.values())))
            light_id = room_to_light.get(rsym)
            if light_id and percept.device_states.get(light_id, {}).get("state") != "on":
                actions.append(
                    CandidateAction(
                        light_id,
                        "turn_on",
                        source_module="Module VI (KBAgent)",
                        reason=f"KB derived NeedsLight({rsym}) via Occupied({rsym}) & Dark({rsym}).",
                    )
                )

        # ASK KB: ShouldTurnOff(d)
        ans_off, _ = step_kb.ask_bc("ShouldTurnOff(d)")
        for sub in ans_off:
            dev_id = str(next(iter(sub.values())))
            if percept.device_states.get(dev_id, {}).get("state") == "on":
                actions.append(
                    CandidateAction(
                        dev_id,
                        "turn_off",
                        source_module="Module VI (KBAgent)",
                        reason=f"KB derived ShouldTurnOff({dev_id}).",
                    )
                )

        # ASK KB: ShouldClose(d)
        ans_close, _ = step_kb.ask_bc("ShouldClose(d)")
        for sub in ans_close:
            dev_id = str(next(iter(sub.values())))
            if percept.device_states.get(dev_id, {}).get("state") == "open":
                actions.append(
                    CandidateAction(
                        dev_id,
                        "close",
                        source_module="Module VI (KBAgent)",
                        reason=f"KB derived ShouldClose({dev_id}) due to GasLeak.",
                    )
                )

        for act in actions:
            tag = f"{act.device_id}_{act.action}"
            self.kb.tell(self.make_action_sentence(tag, self.t))
            self.action_history.append((self.t, tag))

        self.t += 1
        return actions
