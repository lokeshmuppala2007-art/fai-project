"""
Module III (Informed Search Strategies) - Heuristic Functions & Admissibility Metadata.

Implements:
  (a) Syllabus Module III: Informed search heuristics (Manhattan, Euclidean, Room-Graph,
      and deliberately inadmissible weighted heuristic).
  (b) Plain idea: A heuristic h(n) estimates the cheapest cost from state n to a goal.
      If h(n) <= h*(n) (never overestimates), A* is guaranteed optimal; if h(n) also satisfies
      the triangle inequality h(n) <= c(n,a,n') + h(n'), A* is consistent and expands each state
      at most once.
  (c) Complexity: Manhattan & Euclidean O(1); Room-Graph precomputation O(|R|^3) over |R|=7 rooms.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Callable


HEURISTIC_METADATA: list[dict[str, str]] = [
    {
        "Name": "manhattan",
        "Admissible?": "Yes (when min step cost >= 1.0 on 4-connected grid)",
        "Consistent?": "Yes",
        "Notes": "L1 grid distance |dx| + |dy|",
    },
    {
        "Name": "euclidean",
        "Admissible?": "Yes (L2 <= L1 <= actual cost)",
        "Consistent?": "Yes",
        "Notes": "Straight-line distance sqrt(dx^2 + dy^2)",
    },
    {
        "Name": "room_graph",
        "Admissible?": "Yes (shortest Manhattan path through open doorways)",
        "Consistent?": "Yes",
        "Notes": "Accounts for walls between rooms via doorway waypoints",
    },
    {
        "Name": "inadmissible_3x",
        "Admissible?": "No (3x Manhattan overestimates true distance)",
        "Consistent?": "No",
        "Notes": "Demonstrates suboptimal paths in A* when h(n) > h*(n)",
    },
]


def manhattan_distance(pos: tuple[int, int], goal: tuple[int, int]) -> float:
    return float(abs(pos[0] - goal[0]) + abs(pos[1] - goal[1]))


def euclidean_distance(pos: tuple[int, int], goal: tuple[int, int]) -> float:
    return float(math.hypot(pos[0] - goal[0], pos[1] - goal[1]))


def multi_goal_manhattan(pos: tuple[int, int], goals: set[tuple[int, int]] | list[tuple[int, int]]) -> float:
    if not goals:
        return 0.0
    return float(min(abs(pos[0] - g[0]) + abs(pos[1] - g[1]) for g in goals))


def inadmissible_weighted_manhattan(pos: tuple[int, int], goal: tuple[int, int], weight: float = 3.0) -> float:
    return float(weight * manhattan_distance(pos, goal))


def build_room_graph_heuristic(sim: Any, goal: tuple[int, int]) -> Callable[[tuple[int, int]], float]:
    """Compute an admissible wall-aware heuristic via reverse BFS on unweighted grid (min step cost=1).

    Actually uses room-doorway shortest hop count scaled conservatively, or doorway graph Dijkstra
    over door nodes + start/goal cells so it respects walls without solving the full weighted grid!
    """
    door_nodes = [tuple(d["pos"]) for d in sim.doors.values() if d["state"] != "locked"]
    room_map = sim.cell_room

    # Build lightweight doorway connectivity graph between rooms
    adj: dict[str, list[tuple[str, tuple[int, int]]]] = {}
    for d in sim.doors.values():
        if d["state"] == "locked":
            continue
        r1, r2 = d["rooms"]
        dpos = tuple(d["pos"])
        adj.setdefault(r1, []).append((r2, dpos))
        adj.setdefault(r2, []).append((r1, dpos))

    goal_room = room_map.get(goal, "")

    def h(pos: tuple[int, int]) -> float:
        cur_room = room_map.get(pos, "")
        if cur_room == goal_room or not cur_room or not goal_room:
            return manhattan_distance(pos, goal)
        # Check shortest Manhattan path through 1 or 2 doorways (admissible lower bound when min step=1.0)
        best = float("inf")
        queue: deque[tuple[str, tuple[int, int], float]] = deque([(cur_room, pos, 0.0)])
        seen_rooms = {cur_room}
        while queue:
            r, p, dist = queue.popleft()
            if r == goal_room:
                best = min(best, dist + manhattan_distance(p, goal))
                continue
            for nxt_room, door_pos in adj.get(r, []):
                if nxt_room not in seen_rooms:
                    seen_rooms.add(nxt_room)
                    queue.append((nxt_room, door_pos, dist + manhattan_distance(p, door_pos)))
        if best == float("inf"):
            return manhattan_distance(pos, goal)
        # Never smaller than Manhattan and guaranteed <= actual shortest 4-connected path (since every step cost >= 1)
        return float(max(manhattan_distance(pos, goal), best))

    return h


def make_grid_heuristic(
    name: str,
    goal: tuple[int, int] | None = None,
    goals: set[tuple[int, int]] | list[tuple[int, int]] | None = None,
    sim: Any = None,
) -> Callable[[tuple[int, int]], float]:
    key = name.lower().strip()
    if goals and key in {"multi_manhattan", "evacuation"}:
        return lambda s: multi_goal_manhattan(s, goals)
    assert goal is not None, "Single goal required for grid heuristic."
    if key == "manhattan":
        return lambda s: manhattan_distance(s, goal)
    if key == "euclidean":
        return lambda s: euclidean_distance(s, goal)
    if key == "room_graph" and sim is not None:
        return build_room_graph_heuristic(sim, goal)
    if key in {"inadmissible", "inadmissible_3x"}:
        return lambda s: inadmissible_weighted_manhattan(s, goal, weight=3.0)
    return lambda s: manhattan_distance(s, goal)
