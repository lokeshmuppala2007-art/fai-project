"""
Module VII (State Space Planning) - STRIPS Representation & Problem-Solving vs. Planning Comparison.

Implements:
  (a) Syllabus Module VII: Basic Representation of Plans (STRIPS states as sets of ground
      literals, action schemas with preconditions & add/delete lists) and From Problem-Solving
      to Planning.
  (b) Plain idea: Unlike atomic search states, STRIPS decomposes states into factored fluents
      and actions with preconditions, add effects, and delete effects. This structure allows
      planners to regress backward from goals and build relaxed-plan heuristics instead of
      blindly searching an exponential state space.
  (c) Complexity: Action applicability & state transition take O(|pre| + |eff|); planning state
      space is up to 2^|fluents|, pruned heavily by factored heuristics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
from typing import Any


@dataclass(frozen=True)
class Literal:
    """Ground or lifted predicate literal (e.g., Locked(front_door_lock) or ~On(tv_living))."""

    pred: str
    args: tuple[str, ...] = ()
    positive: bool = True

    def __str__(self) -> str:
        core = f"{self.pred}({', '.join(self.args)})" if self.args else self.pred
        return core if self.positive else f"~{core}"

    def negate(self) -> Literal:
        return Literal(self.pred, self.args, positive=not self.positive)

    def subst(self, mapping: dict[str, str]) -> Literal:
        return Literal(
            self.pred,
            tuple(mapping.get(a, a) for a in self.args),
            positive=self.positive,
        )

    @classmethod
    def parse(cls, text: str) -> Literal:
        s = text.strip()
        pos = True
        if s.startswith("~"):
            pos = False
            s = s[1:].strip()
        if "(" in s and s.endswith(")"):
            pred, rest = s.split("(", 1)
            args = tuple(a.strip() for a in rest[:-1].split(",") if a.strip())
            return cls(pred.strip(), args, positive=pos)
        return cls(s, (), positive=pos)


@dataclass(frozen=True)
class GroundAction:
    """Instantiated STRIPS operator with preconditions, add list, and delete list."""

    name: str
    pre_pos: frozenset[Literal]
    pre_neg: frozenset[Literal]
    add_eff: frozenset[Literal]
    del_eff: frozenset[Literal]
    is_noop: bool = False

    def is_applicable(self, state: frozenset[Literal]) -> bool:
        return self.pre_pos.issubset(state) and self.pre_neg.isdisjoint(state)

    def apply(self, state: frozenset[Literal]) -> frozenset[Literal]:
        return (state - self.del_eff) | self.add_eff

    def __str__(self) -> str:
        return self.name


@dataclass
class ActionSchema:
    """Lifted STRIPS action schema parameterized by variables (e.g. ?d, ?r)."""

    name: str
    params: tuple[str, ...]
    preconds: tuple[Literal, ...]
    effects: tuple[Literal, ...]

    def instantiate(self, objects: list[str], valid_types: dict[str, set[str]] | None = None) -> list[GroundAction]:
        if not self.params:
            return [self._bind({})]
        combos = itertools.product(objects, repeat=len(self.params))
        out: list[GroundAction] = []
        for vals in combos:
            if len(set(vals)) != len(vals) and len(self.params) > 1:
                # For multi-param actions like Walk(from, to), disallow from == to
                continue
            mapping = dict(zip(self.params, vals))
            out.append(self._bind(mapping))
        return out

    def _bind(self, mapping: dict[str, str]) -> GroundAction:
        pre_pos = frozenset(l.subst(mapping) for l in self.preconds if l.positive)
        pre_neg = frozenset(Literal(l.pred, l.args, True).subst(mapping) for l in self.preconds if not l.positive)
        add_eff = frozenset(l.subst(mapping) for l in self.effects if l.positive)
        del_eff = frozenset(Literal(l.pred, l.args, True).subst(mapping) for l in self.effects if not l.positive)
        arg_str = ", ".join(mapping[p] for p in self.params)
        label = f"{self.name}({arg_str})" if self.params else self.name
        return GroundAction(name=label, pre_pos=pre_pos, pre_neg=pre_neg, add_eff=add_eff, del_eff=del_eff)


@dataclass
class PlanningProblem:
    name: str
    initial_state: frozenset[Literal]
    goal_pos: frozenset[Literal]
    goal_neg: frozenset[Literal] = field(default_factory=frozenset)
    actions: list[GroundAction] = field(default_factory=list)

    def goal_satisfied(self, state: frozenset[Literal]) -> bool:
        return self.goal_pos.issubset(state) and self.goal_neg.isdisjoint(state)


@dataclass
class PlanResult:
    planner: str
    found: bool
    actions: list[GroundAction] = field(default_factory=list)
    plan_length: int = 0
    nodes_expanded: int = 0
    runtime_ms: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def action_names(self) -> list[str]:
        return [a.name for a in self.actions]


def verify_plan_in_strips(problem: PlanningProblem, plan: list[GroundAction]) -> tuple[bool, str]:
    """Simulate a sequential ground plan from initial_state and check goal satisfaction."""
    state = problem.initial_state
    for idx, act in enumerate(plan):
        if not act.is_applicable(state):
            missing = [str(p) for p in act.pre_pos if p not in state]
            return False, f"Step {idx} ({act.name}) precondition failed; missing {missing}."
        state = act.apply(state)
    if not problem.goal_satisfied(state):
        missing_g = [str(g) for g in problem.goal_pos if g not in state]
        return False, f"Goal unsatisfied after plan; missing {missing_g}."
    return True, "Plan executed cleanly and satisfied all goals."
