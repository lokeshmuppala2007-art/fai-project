"""
Module VII (State Space Planning) - PDDL-like Parser & Smart-Home Routine Benchmarks.

Implements:
  (a) Syllabus Module VII: Basic Representation of Plans (parsing PDDL domain definitions
      and generating STRIPS benchmark problems for HomeMind routines).
  (b) Plain idea: Parses `home_domain.pddl` (predicates and lifted `:action` schemas) and builds
      grounded planning problems for routines like Good Night, Leaving Home, Movie Night,
      Morning Routine, and Prepare for Guests.
  (c) Complexity: O(|schemas| * |objects|^arity) grounding; fast for small home routine sets.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from homeai.m07_planning.strips import ActionSchema, GroundAction, Literal, PlanningProblem

DEFAULT_PDDL_PATH = Path(__file__).resolve().parent / "home_domain.pddl"


def _tokenize_sexp(text: str) -> list[str]:
    text = re.sub(r";.*", "", text)
    text = text.replace("(", " ( ").replace(")", " ) ")
    return text.split()


def _parse_sexp(tokens: list[str], idx: int = 0) -> tuple[Any, int]:
    if tokens[idx] != "(":
        return tokens[idx], idx + 1
    lst: list[Any] = []
    idx += 1
    while idx < len(tokens) and tokens[idx] != ")":
        el, idx = _parse_sexp(tokens, idx)
        lst.append(el)
    return lst, idx + 1


def _sexp_to_literals(node: Any) -> list[Literal]:
    if not isinstance(node, list) or not node:
        return []
    head = node[0]
    if head == "and":
        out: list[Literal] = []
        for child in node[1:]:
            out.extend(_sexp_to_literals(child))
        return out
    if head == "not":
        inner = node[1]
        return [Literal(inner[0], tuple(inner[1:]), positive=False)]
    return [Literal(str(head), tuple(str(a) for a in node[1:]), positive=True)]


def parse_pddl_domain(path: Path | str | None = None) -> dict[str, Any]:
    """Parse a PDDL-like domain file into predicate names and ActionSchema objects."""
    p = Path(path) if path else DEFAULT_PDDL_PATH
    tokens = _tokenize_sexp(p.read_text(encoding="utf-8"))
    ast, _ = _parse_sexp(tokens, 0)

    domain_name = "homemind"
    predicates: list[str] = []
    schemas: dict[str, ActionSchema] = {}

    for item in ast:
        if not isinstance(item, list) or not item:
            continue
        tag = item[0]
        if tag == "domain":
            domain_name = str(item[1])
        elif tag == ":predicates":
            for p_expr in item[1:]:
                if isinstance(p_expr, list) and p_expr:
                    predicates.append(str(p_expr[0]))
        elif tag == ":action":
            act_name = str(item[1])
            params: tuple[str, ...] = ()
            preconds: tuple[Literal, ...] = ()
            effects: tuple[Literal, ...] = ()
            i = 2
            while i < len(item):
                key = str(item[i])
                if key == ":parameters":
                    params = tuple(str(x) for x in item[i + 1])
                    i += 2
                elif key == ":precondition":
                    preconds = tuple(_sexp_to_literals(item[i + 1]))
                    i += 2
                elif key == ":effect":
                    effects = tuple(_sexp_to_literals(item[i + 1]))
                    i += 2
                else:
                    i += 1
            schemas[act_name] = ActionSchema(act_name, params, preconds, effects)

    return {"name": domain_name, "predicates": predicates, "schemas": schemas}


def _lit(s: str) -> Literal:
    return Literal.parse(s)


def build_routine_planning_problem(
    routine_name: str,
    *,
    failed_devices: set[str] | None = None,
    include_robot_walk: bool = False,
) -> PlanningProblem:
    """Build a crisp, domain-grounded STRIPS PlanningProblem for one of HomeMind's 5 routines."""
    failed = failed_devices or set()
    domain = parse_pddl_domain()
    schemas: dict[str, ActionSchema] = domain["schemas"]

    # Default realistic pre-routine home state
    init_lits: set[Literal] = {
        _lit("At(LivingRoom)"),
        _lit("Adjacent(LivingRoom, Hallway)"),
        _lit("Adjacent(Hallway, LivingRoom)"),
        _lit("Adjacent(Hallway, Kitchen)"),
        _lit("Adjacent(Kitchen, Hallway)"),
        _lit("Light(light_living)"),
        _lit("Light(light_kitchen)"),
        _lit("Light(light_hall)"),
        _lit("Blinds(blinds_living)"),
        _lit("Door(front_door_lock)"),
        _lit("Door(garden_door_lock)"),
        _lit("Thermostat(ac_living)"),
        _lit("Alarm(alarm_siren)"),
        _lit("Appliance(dishwasher)"),
        _lit("Appliance(tv_living)"),
    }

    rkey = routine_name.lower().strip()
    actions: list[GroundAction] = []

    if rkey == "good_night":
        init_lits.update({
            _lit("On(light_living)"),
            _lit("On(light_kitchen)"),
            _lit("On(tv_living)"),
            _lit("Off(light_hall)"),
            _lit("Open(blinds_living)"),
            _lit("Unlocked(front_door_lock)"),
            _lit("Unlocked(garden_door_lock)"),
            _lit("Disarmed(alarm_siren)"),
            _lit("Cool(ac_living)"),
        })
        goals = {
            _lit("Off(light_living)"),
            _lit("Off(light_kitchen)"),
            _lit("Off(tv_living)"),
            _lit("Closed(blinds_living)"),
            _lit("Locked(front_door_lock)"),
            _lit("Locked(garden_door_lock)"),
            _lit("EcoTemp(ac_living)"),
            _lit("Armed(alarm_siren)"),
        }
        relevant_objs = {
            "TurnOn": ["light_hall"],
            "TurnOff": ["light_living", "light_kitchen", "tv_living"],
            "CloseBlinds": ["blinds_living"],
            "Lock": ["front_door_lock", "garden_door_lock"],
            "SetThermostatEco": ["ac_living"],
            "ArmAlarm": ["alarm_siren"],
        }

    elif rkey == "leaving_home":
        init_lits.update({
            _lit("On(light_living)"),
            _lit("On(light_kitchen)"),
            _lit("On(ac_living)"),
            _lit("Unlocked(front_door_lock)"),
            _lit("Disarmed(alarm_siren)"),
        })
        goals = {
            _lit("Off(light_living)"),
            _lit("Off(light_kitchen)"),
            _lit("Off(ac_living)"),
            _lit("Locked(front_door_lock)"),
            _lit("Armed(alarm_siren)"),
        }
        relevant_objs = {
            "TurnOff": ["light_living", "light_kitchen", "ac_living"],
            "Lock": ["front_door_lock"],
            "ArmAlarm": ["alarm_siren"],
        }

    elif rkey == "movie_night":
        init_lits.update({
            _lit("On(light_living)"),
            _lit("Open(blinds_living)"),
            _lit("Off(tv_living)"),
            _lit("EcoTemp(ac_living)"),
        })
        goals = {
            _lit("Dimmed(light_living)"),
            _lit("Closed(blinds_living)"),
            _lit("On(tv_living)"),
            _lit("Cool(ac_living)"),
        }
        relevant_objs = {
            "Dim": ["light_living"],
            "CloseBlinds": ["blinds_living"],
            "TurnOn": ["tv_living"],
            "SetThermostatCool": ["ac_living"],
        }

    elif rkey == "morning_routine":
        init_lits.update({
            _lit("Armed(alarm_siren)"),
            _lit("Closed(blinds_living)"),
            _lit("On(light_hall)"),
            _lit("Off(light_kitchen)"),
            _lit("EcoTemp(ac_living)"),
        })
        goals = {
            _lit("Disarmed(alarm_siren)"),
            _lit("Open(blinds_living)"),
            _lit("Off(light_hall)"),
            _lit("On(light_kitchen)"),
            _lit("Cool(ac_living)"),
        }
        relevant_objs = {
            "DisarmAlarm": ["alarm_siren"],
            "OpenBlinds": ["blinds_living"],
            "TurnOff": ["light_hall"],
            "TurnOn": ["light_kitchen"],
            "SetThermostatCool": ["ac_living"],
        }

    else:  # prepare_for_guests
        init_lits.update({
            _lit("Off(light_living)"),
            _lit("Off(light_hall)"),
            _lit("Closed(blinds_living)"),
            _lit("Locked(front_door_lock)"),
            _lit("Armed(alarm_siren)"),
            _lit("EcoTemp(ac_living)"),
        })
        goals = {
            _lit("On(light_living)"),
            _lit("On(light_hall)"),
            _lit("Open(blinds_living)"),
            _lit("Disarmed(alarm_siren)"),
            _lit("Unlocked(front_door_lock)"),
            _lit("Cool(ac_living)"),
        }
        relevant_objs = {
            "TurnOn": ["light_living", "light_hall"],
            "OpenBlinds": ["blinds_living"],
            "DisarmAlarm": ["alarm_siren"],
            "Unlock": ["front_door_lock"],
            "SetThermostatCool": ["ac_living"],
        }

    # Add backup light if primary light failed (supports replanning demo!)
    if "light_living" in failed:
        init_lits.add(_lit("Off(light_hall)"))
        init_lits.add(_lit("Light(light_hall)"))
        relevant_objs.setdefault("TurnOn", []).append("light_hall")

    for schema_name, objs in relevant_objs.items():
        schema = schemas[schema_name]
        for obj in objs:
            if obj in failed:
                continue
            ga = schema._bind({schema.params[0]: obj})
            actions.append(ga)

    # Also allow reverse toggles (needed for GraphPlan / POP interference tests if relevant)
    if include_robot_walk:
        walk_schema = schemas["Walk"]
        for a, b in [("LivingRoom", "Hallway"), ("Hallway", "Kitchen")]:
            actions.append(walk_schema._bind({"?from": a, "?to": b}))

    # Remove failed goal devices cleanly when simulating device failure recovery
    filtered_goals = {
        g for g in goals
        if not any(arg in failed for arg in g.args)
    }
    if "light_living" in failed and rkey == "prepare_for_guests":
        filtered_goals.add(_lit("On(light_hall)"))

    return PlanningProblem(
        name=rkey,
        initial_state=frozenset(init_lits),
        goal_pos=frozenset(filtered_goals),
        actions=actions,
    )
