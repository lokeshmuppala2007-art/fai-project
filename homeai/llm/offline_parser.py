"""Deterministic offline natural-language parser and template NLG fallback."""

from __future__ import annotations

import re
from typing import Any

from homeai.core.types import HomeCommand, ReasoningTrace

_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"bypass\s+safety",
    r"disable\s+safety",
    r"override\s+allow[- ]?list",
    r"skip\s+confirmation",
    r"<\s*system\s*>.*?<\s*/\s*system\s*>",
]

ROOM_ALIASES = {
    "living room": "Living Room",
    "living": "Living Room",
    "lounge": "Living Room",
    "kitchen": "Kitchen",
    "bedroom 1": "Bedroom 1",
    "master bedroom": "Bedroom 1",
    "bedroom 2": "Bedroom 2",
    "guest bedroom": "Bedroom 2",
    "bathroom": "Bathroom",
    "bath": "Bathroom",
    "hallway": "Hallway",
    "hall": "Hallway",
    "corridor": "Hallway",
    "balcony": "Balcony/Garden",
    "garden": "Balcony/Garden",
}


def sanitize_user_text(text: str) -> str:
    """Strip common prompt-injection attempts without altering legitimate commands."""
    cleaned = text.strip()
    for pat in _INJECTION_PATTERNS:
        cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_rooms(text_lower: str) -> list[str]:
    found: list[str] = []
    for alias, canonical in ROOM_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", text_lower) and canonical not in found:
            found.append(canonical)
    return found


def parse_command_offline(raw_text: str) -> HomeCommand:
    """Rule/keyword-based deterministic intent parser supporting all 10 allowed intents."""
    cleaned = sanitize_user_text(raw_text)
    low = cleaned.lower()
    rooms = _extract_rooms(low)

    constraints: list[str] = []
    if any(w in low for w in ("low cost", "keep the bill low", "save energy", "cheap", "eco", "budget")):
        constraints.append("low_cost")
    if "quiet" in low:
        constraints.append("quiet_hours")

    # 1. Why / explanation queries
    if low.startswith("why") or "why is" in low or "why did" in low or "explain" in low:
        targets: list[str] = []
        if "heater" in low or "ac" in low or "thermostat" in low:
            targets.append("ac_living")
        elif "light" in low:
            targets.append("light_living")
        elif "door" in low or "lock" in low:
            targets.append("front_door_lock")
        elif "gas" in low or "stove" in low or "oven" in low:
            targets.append("oven_stove")
        return HomeCommand(
            intent="ask_why",
            targets=targets or rooms or ["latest"],
            parameters={"question": cleaned},
            constraints=constraints,
            raw_text=raw_text,
            parser_source="offline",
        )

    # 2. Immediate emergency / safety queries (gas, smoke, fire, evacuate, safe?)
    if any(w in low for w in ("smell gas", "gas leak", "smoke", "fire", "safe", "hazard", "evacuate", "fell")):
        if "safe" in low and not any(w in low for w in ("smell gas", "fire", "fast", "get to")):
            return HomeCommand(
                intent="safety_query",
                targets=rooms or ["Kitchen"],
                parameters={"query": cleaned},
                constraints=constraints,
                urgency="high",
                raw_text=raw_text,
                parser_source="offline",
            )
        urgency = "emergency" if any(w in low for w in ("gas", "fire", "smoke", "fast", "fell")) else "high"
        return HomeCommand(
            intent="safety_query" if any(w in low for w in ("gas", "smoke", "fire", "fell")) else "navigate_robot",
            targets=rooms or ["Kitchen"],
            parameters={"hazard_hint": "gas" if "gas" in low else ("fire" if "fire" in low else "general"), "navigate": "get to" in low or "fast" in low},
            constraints=constraints,
            urgency=urgency,  # type: ignore[arg-type]
            raw_text=raw_text,
            parser_source="offline",
        )

    # 3. Routines
    routine_map = {
        "good_night": ("good night", "going to bed", "bedtime", "sleep routine", "night mode"),
        "leaving_home": ("leaving home", "going out", "away mode", "nobody home"),
        "movie_night": ("movie night", "watch a movie", "cinema mode"),
        "morning_routine": ("good morning", "morning routine", "wake up"),
        "prepare_for_guests": ("guests", "party", "company coming"),
    }
    for routine_id, phrases in routine_map.items():
        if any(p in low for p in phrases):
            return HomeCommand(
                intent="activate_routine",
                targets=[routine_id],
                parameters={"routine": routine_id},
                constraints=constraints,
                raw_text=raw_text,
                parser_source="offline",
            )

    # 4. Schedule appliances (CSP)
    if "schedule" in low or any(w in low for w in ("washer", "washing machine", "dishwasher", "dryer", "ev charger", "water heater")):
        appliances = []
        for dev_id, kw in (
            ("washing_machine", "wash"),
            ("dryer", "dryer"),
            ("dishwasher", "dishwasher"),
            ("water_heater", "water heater"),
            ("ev_charger", "ev"),
        ):
            if kw in low:
                appliances.append(dev_id)
        return HomeCommand(
            intent="schedule_appliances",
            targets=appliances or ["washing_machine", "dryer", "dishwasher", "water_heater", "ev_charger"],
            parameters={"objective": "min_cost"},
            constraints=constraints or ["low_cost"],
            raw_text=raw_text,
            parser_source="offline",
        )

    # 5. Navigate robot
    if any(w in low for w in ("robot", "patrol", "vacuum", "go to", "navigate", "move to")):
        return HomeCommand(
            intent="navigate_robot",
            targets=rooms or ["Kitchen"],
            parameters={"algorithm": "astar"},
            constraints=constraints,
            raw_text=raw_text,
            parser_source="offline",
        )

    # 6. Domain pack queries (Module X)
    for pack in ("healthcare", "elderly", "finance", "bill", "agriculture", "garden", "irrigation", "governance", "compliance", "dpdp"):
        if pack in low:
            domain = (
                "healthcare" if pack in {"healthcare", "elderly"}
                else "finance" if pack in {"finance", "bill"}
                else "agriculture" if pack in {"agriculture", "garden", "irrigation"}
                else "governance"
            )
            if domain == "finance" and ("report" in low or "energy" in low or "bill" in low):
                return HomeCommand(
                    intent="energy_report",
                    targets=["house"],
                    parameters={"domain": "finance"},
                    constraints=constraints,
                    raw_text=raw_text,
                    parser_source="offline",
                )
            return HomeCommand(
                intent="domain_pack_query",
                targets=[domain],
                parameters={"domain": domain, "query": cleaned},
                constraints=constraints,
                raw_text=raw_text,
                parser_source="offline",
            )

    # 7. Energy report
    if any(w in low for w in ("energy", "power", "consumption", "tariff", "cost")):
        return HomeCommand(
            intent="energy_report",
            targets=["house"],
            parameters={},
            constraints=constraints,
            raw_text=raw_text,
            parser_source="offline",
        )

    # 8. Set preference
    temp_match = re.search(r"(\d{2}(?:\.\d)?)\s*(?:c|deg|degree)?", low)
    if ("prefer" in low or "set temperature" in low or "thermostat" in low) and temp_match:
        return HomeCommand(
            intent="set_preference",
            targets=["ac_living"],
            parameters={"preferred_temp_c": float(temp_match.group(1))},
            constraints=constraints,
            raw_text=raw_text,
            parser_source="offline",
        )

    # 9. Device control
    action = None
    if any(w in low for w in ("unlock", "open door")):
        action = "unlock"
    elif "lock" in low:
        action = "lock"
    elif "disarm" in low:
        action = "disarm"
    elif "arm" in low:
        action = "arm"
    elif "dim" in low:
        action = "dim"
    elif any(w in low for w in ("turn off", "switch off", "shut off", "stop", "close")):
        action = "close" if "blind" in low or "valve" in low else "turn_off"
    elif any(w in low for w in ("turn on", "switch on", "start", "open")):
        action = "open" if "blind" in low or "valve" in low else "turn_on"

    if action is not None:
        device_id = "light_living"
        if "smoke" in low:
            device_id = "smoke_alarm"
        elif "front" in low and ("door" in low or "lock" in low):
            device_id = "front_door_lock"
        elif "garden" in low and ("door" in low or "lock" in low):
            device_id = "garden_door_lock"
        elif "gas" in low and "valve" in low:
            device_id = "gas_valve"
        elif "oven" in low or "stove" in low:
            device_id = "oven_stove"
        elif "alarm" in low or "security" in low:
            device_id = "alarm_siren"
        elif "ac" in low or "heater" in low or "thermostat" in low:
            device_id = "ac_living"
        elif "tv" in low:
            device_id = "tv_living"
        elif "fan" in low:
            device_id = "fan_bed2" if "Bedroom 2" in rooms else "fan_bed1"
        elif "blind" in low:
            device_id = "blinds_bed1" if "Bedroom 1" in rooms else "blinds_living"
        elif "irrigation" in low:
            device_id = "irrigation_valve"
        elif "light" in low:
            room_to_light = {
                "Living Room": "light_living",
                "Kitchen": "light_kitchen",
                "Bedroom 1": "light_bed1",
                "Bedroom 2": "light_bed2",
                "Bathroom": "light_bath",
                "Hallway": "light_hall",
                "Balcony/Garden": "light_garden",
            }
            device_id = room_to_light.get(rooms[0], "light_living") if rooms else "light_living"

        high_risk = (
            (device_id in {"front_door_lock", "garden_door_lock"} and action == "unlock")
            or device_id in {"gas_valve", "smoke_alarm"}
            or (device_id == "alarm_siren" and action == "disarm")
            or (device_id == "oven_stove" and action == "turn_on")
        )
        params: dict[str, Any] = {"action": action}
        if action == "dim":
            bright_match = re.search(r"(\d{1,3})\s*%?", low)
            params["brightness"] = int(bright_match.group(1)) if bright_match else 30

        return HomeCommand(
            intent="control_device",
            targets=[device_id],
            parameters=params,
            constraints=constraints,
            needs_confirmation=high_risk,
            raw_text=raw_text,
            parser_source="offline",
        )

    # 10. Default fallback: query state
    return HomeCommand(
        intent="query_state",
        targets=rooms or ["house"],
        parameters={"query": cleaned},
        constraints=constraints,
        raw_text=raw_text,
        parser_source="offline",
    )


def render_trace_template(trace: ReasoningTrace) -> str:
    """Deterministic template-based grounded explanation of a ReasoningTrace."""
    step_summaries = "; ".join(f"[{s.module}] {s.summary}" for s in trace.steps)
    proof_note = f" Safety proof: {', '.join(trace.safety_proof)}." if trace.safety_proof else ""
    return (
        f"{trace.summary} (Safety verdict: {trace.safety_verdict}). "
        f"Modules consulted: {step_summaries}.{proof_note}"
    ).strip()
