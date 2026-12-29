"""
Module II (Uninformed Search Strategies) - State Space Problem & Node Definitions.

Implements:
  (a) Syllabus Module II: State space search formulation (AIMA-style Problem & Node) and
      concrete HomeMind problems (robot navigation, emergency evacuation, scene configuration).
  (b) Plain idea: Any search problem defines an initial state, valid actions, a transition model
      `result(s, a)`, a goal test, and step costs. Algorithms explore a search tree of `Node`
      objects linking back to parents so a solution path can be extracted once a goal is reached.
  (c) Complexity: Node path extraction is O(d) in solution depth d; problem step generation is
      O(b) where b is the branching factor (up to 4 on the grid).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class Problem(ABC):
    """AIMA-style abstract search problem."""

    def __init__(self, initial_state: Any, goal: Any = None) -> None:
        self.initial_state = initial_state
        self.goal = goal

    @abstractmethod
    def actions(self, state: Any) -> list[Any]:
        """Return valid actions available from `state`."""

    @abstractmethod
    def result(self, state: Any, action: Any) -> Any:
        """Return the resulting state after executing `action` in `state`."""

    def goal_test(self, state: Any) -> bool:
        return state == self.goal

    def step_cost(self, state: Any, action: Any, next_state: Any) -> float:
        return 1.0


class Node:
    """Search tree node storing state, parent pointer, action, path_cost g(n), and depth."""

    __slots__ = ("state", "parent", "action", "path_cost", "depth")

    def __init__(
        self,
        state: Any,
        parent: Node | None = None,
        action: Any = None,
        path_cost: float = 0.0,
    ) -> None:
        self.state = state
        self.parent = parent
        self.action = action
        self.path_cost = path_cost
        self.depth = 0 if parent is None else parent.depth + 1

    def expand(self, problem: Problem) -> list[Node]:
        children: list[Node] = []
        for action in problem.actions(self.state):
            next_state = problem.result(self.state, action)
            cost = self.path_cost + problem.step_cost(self.state, action, next_state)
            children.append(Node(next_state, parent=self, action=action, path_cost=cost))
        return children

    def path(self) -> list[Node]:
        node: Node | None = self
        rev: list[Node] = []
        while node is not None:
            rev.append(node)
            node = node.parent
        return list(reversed(rev))

    def solution(self) -> list[Any]:
        return [n.action for n in self.path()[1:]]

    def states(self) -> list[Any]:
        return [n.state for n in self.path()]

    def __lt__(self, other: Node) -> bool:
        return self.path_cost < other.path_cost


@dataclass
class SearchResult:
    """Standardized output and instrumentation from any search algorithm."""

    algorithm: str
    found: bool
    status: str  # "found", "failure", "cutoff"
    actions: list[Any] = field(default_factory=list)
    states: list[Any] = field(default_factory=list)
    path_cost: float = 0.0
    depth: int = 0
    nodes_generated: int = 0
    nodes_expanded: int = 0
    max_frontier_size: int = 0
    max_depth: int = 0
    runtime_ms: float = 0.0
    history: list[dict[str, Any]] = field(default_factory=list)


class GridNavigationProblem(Problem):
    """Robot or occupant navigation on the 12x10 smart-home grid."""

    DIRS = [("N", (0, -1)), ("E", (1, 0)), ("S", (0, 1)), ("W", (-1, 0))]

    def __init__(
        self,
        *,
        width: int,
        height: int,
        walls: set[tuple[int, int]],
        start: tuple[int, int],
        goal: tuple[int, int],
        cell_costs: dict[tuple[int, int], float] | None = None,
        blocked: set[tuple[int, int]] | None = None,
        use_uniform_cost: bool = False,
    ) -> None:
        super().__init__(initial_state=start, goal=goal)
        self.width = width
        self.height = height
        self.walls = walls
        self.blocked = blocked or set()
        self.cell_costs = cell_costs or {}
        self.use_uniform_cost = use_uniform_cost

    @classmethod
    def from_simulator(
        cls,
        sim: Any,
        start: tuple[int, int],
        goal: tuple[int, int],
        *,
        use_uniform_cost: bool = False,
        extra_blocked: set[tuple[int, int]] | None = None,
        allow_closed_doors: bool = True,
    ) -> GridNavigationProblem:
        blocked = set(sim.obstacles) | set(sim.events.active.blocked_cells.keys())
        if extra_blocked:
            blocked |= extra_blocked
        for door in sim.doors.values():
            if door["state"] == "locked" or (door["state"] == "closed" and not allow_closed_doors):
                blocked.add(tuple(door["pos"]))
        return cls(
            width=sim.width,
            height=sim.height,
            walls=set(sim.walls),
            start=start,
            goal=goal,
            cell_costs=dict(sim.cell_cost),
            blocked=blocked,
            use_uniform_cost=use_uniform_cost,
        )

    def actions(self, state: tuple[int, int]) -> list[str]:
        x, y = state
        valid: list[str] = []
        for name, (dx, dy) in self.DIRS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.width and 0 <= ny < self.height:
                if (nx, ny) not in self.walls and (nx, ny) not in self.blocked:
                    valid.append(name)
        return valid

    def result(self, state: tuple[int, int], action: str) -> tuple[int, int]:
        delta = dict(self.DIRS)[action]
        return (state[0] + delta[0], state[1] + delta[1])

    def step_cost(self, state: tuple[int, int], action: str, next_state: tuple[int, int]) -> float:
        if self.use_uniform_cost:
            return 1.0
        return float(self.cell_costs.get(next_state, 1.0))


class EvacuationProblem(GridNavigationProblem):
    """Emergency evacuation toward any safe exit avoiding fire/smoke/gas hazards."""

    def __init__(
        self,
        *,
        width: int,
        height: int,
        walls: set[tuple[int, int]],
        start: tuple[int, int],
        exits: list[tuple[int, int]],
        cell_costs: dict[tuple[int, int], float] | None = None,
        blocked: set[tuple[int, int]] | None = None,
        smoke_cells: set[tuple[int, int]] | None = None,
    ) -> None:
        super().__init__(
            width=width,
            height=height,
            walls=walls,
            start=start,
            goal=exits[0] if exits else start,
            cell_costs=cell_costs,
            blocked=blocked,
            use_uniform_cost=False,
        )
        self.exits = set(exits)
        self.smoke_cells = smoke_cells or set()

    @classmethod
    def from_simulator(
        cls,
        sim: Any,
        start: tuple[int, int],
        *,
        extra_blocked: set[tuple[int, int]] | None = None,
        smoke_cells: set[tuple[int, int]] | None = None,
    ) -> EvacuationProblem:
        blocked = set(sim.obstacles) | set(sim.events.active.blocked_cells.keys())
        if extra_blocked:
            blocked |= extra_blocked
        exits = [tuple(e["pos"]) for e in sim.exits if tuple(e["pos"]) not in blocked]
        return cls(
            width=sim.width,
            height=sim.height,
            walls=set(sim.walls),
            start=start,
            exits=exits,
            cell_costs=dict(sim.cell_cost),
            blocked=blocked,
            smoke_cells=smoke_cells,
        )

    def goal_test(self, state: tuple[int, int]) -> bool:
        return state in self.exits

    def step_cost(self, state: tuple[int, int], action: str, next_state: tuple[int, int]) -> float:
        base = float(self.cell_costs.get(next_state, 1.0))
        if next_state in self.smoke_cells:
            return base + 4.0
        return base


class SceneConfigurationProblem(Problem):
    """Searches device state space to transition from initial configuration to target scene.

    State: tuple of (device_id, state_str) sorted by device_id.
    Step cost: power/time cost associated with actuating each device.
    """

    def __init__(
        self,
        initial_config: dict[str, str],
        target_config: dict[str, str],
        device_costs: dict[str, float] | None = None,
    ) -> None:
        self.device_ids = sorted(set(initial_config.keys()) | set(target_config.keys()))
        init_tuple = tuple((k, initial_config.get(k, "off")) for k in self.device_ids)
        goal_tuple = tuple((k, target_config.get(k, initial_config.get(k, "off"))) for k in self.device_ids)
        super().__init__(initial_state=init_tuple, goal=goal_tuple)
        self.target_map = dict(goal_tuple)
        self.device_costs = device_costs or {}

    def actions(self, state: tuple[tuple[str, str], ...]) -> list[tuple[str, str]]:
        # Allow toggling any device whose current state differs from target
        acts: list[tuple[str, str]] = []
        for dev_id, val in state:
            target_val = self.target_map[dev_id]
            if val != target_val:
                acts.append((dev_id, target_val))
        return acts

    def result(self, state: tuple[tuple[str, str], ...], action: tuple[str, str]) -> tuple[tuple[str, str], ...]:
        dev_id, new_val = action
        return tuple((k, new_val if k == dev_id else v) for k, v in state)

    def step_cost(
        self,
        state: tuple[tuple[str, str], ...],
        action: tuple[str, str],
        next_state: tuple[tuple[str, str], ...],
    ) -> float:
        dev_id, _ = action
        return float(self.device_costs.get(dev_id, 1.0))
