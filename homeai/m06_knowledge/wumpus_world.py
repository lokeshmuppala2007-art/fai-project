"""
Module VI (Knowledge Representation & Reasoning) - Wumpus World Environment & Home Skin.

Implements:
  (a) Syllabus Module VI: The Wumpus World, Environment properties, and Semantics.
  (b) Plain idea: Classic 4x4 grid cave with hidden pits (Breeze in adjacent squares), a
      Wumpus (Stench in adjacent squares), and Gold (Glitter in same square), plus an identical
      HomeMind "Hazard Explorer" skin where pits = gas-leak pockets, Wumpus = intruder, and
      Gold = lost device for the patrol robot.
  (c) Complexity: O(1) per percept/action step on the 4x4 grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


WUMPUS_PEAS = {
    "Performance Measure": "+1000 for climbing out with Gold, -1000 for falling in a Pit or meeting the Wumpus, -1 per step, -10 for using the arrow.",
    "Environment": "4x4 grid of rooms; agent starts at (1,1) facing East; pits, Wumpus, and Gold placed in squares.",
    "Actuators": "Forward, TurnLeft, TurnRight, Grab, Shoot, Climb.",
    "Sensors": "[Stench, Breeze, Glitter, Bump, Scream] (or [UnusualNoise, GasSmell, Ping, Bump, Deterred] in Home Hazard Explorer skin).",
}

ENVIRONMENT_AND_SEMANTICS = {
    "Environment": "Partially observable, deterministic (in classic layout), static, discrete, single-agent, sequential.",
    "Semantics": (
        "Propositional semantics defines truth relative to possible worlds (models) m assigning True/False "
        "to atoms Pit_x_y, Wumpus_x_y, OK_x_y. Entailment KB |= alpha means every model satisfying KB "
        "also satisfies alpha; sound inference rules only derive entailed sentences."
    ),
}

DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # E, N, W, S (0, 1, 2, 3)
DIR_NAMES = ["East", "North", "West", "South"]


@dataclass
class WumpusPercept:
    stench: bool = False
    breeze: bool = False
    glitter: bool = False
    bump: bool = False
    scream: bool = False

    def as_list(self, skin: str = "classic") -> list[str]:
        if skin == "home":
            labels = [
                ("UnusualNoise", self.stench),
                ("GasSmell", self.breeze),
                ("DevicePing", self.glitter),
                ("WallBump", self.bump),
                ("IntruderDeterred", self.scream),
            ]
        else:
            labels = [
                ("Stench", self.stench),
                ("Breeze", self.breeze),
                ("Glitter", self.glitter),
                ("Bump", self.bump),
                ("Scream", self.scream),
            ]
        return [name for name, val in labels if val]


class WumpusWorld:
    """Classic 4x4 Wumpus World simulator with optional HomeMind Hazard Explorer skin."""

    def __init__(
        self,
        size: int = 4,
        pits: set[tuple[int, int]] | None = None,
        wumpus: tuple[int, int] | None = None,
        gold: tuple[int, int] | None = None,
        seed: int = 42,
        pit_prob: float = 0.2,
        skin: str = "classic",
    ) -> None:
        self.size = size
        self.seed = seed
        self.pit_prob = pit_prob
        self.skin = skin
        self.rng = np.random.default_rng(seed)

        if pits is not None and wumpus is not None and gold is not None:
            self.pits = set(pits)
            self.wumpus = wumpus
            self.gold = gold
        else:
            self._generate_layout()

        self.agent_pos: tuple[int, int] = (1, 1)
        self.dir_idx: int = 0  # East
        self.wumpus_alive: bool = True
        self.has_arrow: bool = True
        self.has_gold: bool = False
        self.alive: bool = True
        self.climbed_out: bool = False
        self.score: int = 0
        self.steps: int = 0
        self.last_bump: bool = False
        self.last_scream: bool = False

    def _generate_layout(self) -> None:
        candidates = [
            (x, y)
            for x in range(1, self.size + 1)
            for y in range(1, self.size + 1)
            if (x, y) != (1, 1)
        ]
        # Keep (1,2) and (2,1) safe enough in random layouts or standard AIMA distribution
        self.pits = {c for c in candidates if self.rng.random() < self.pit_prob}
        self.wumpus = candidates[int(self.rng.integers(0, len(candidates)))]
        # Place gold on a cell without a pit (so solvable caves actually have reachable gold)
        gold_cands = [c for c in candidates if c not in self.pits] or candidates
        self.gold = gold_cands[int(self.rng.integers(0, len(gold_cands)))]

    def neighbors(self, pos: tuple[int, int]) -> list[tuple[int, int]]:
        x, y = pos
        out: list[tuple[int, int]] = []
        for dx, dy in DIRS:
            nx, ny = x + dx, y + dy
            if 1 <= nx <= self.size and 1 <= ny <= self.size:
                out.append((nx, ny))
        return out

    def get_percept(self) -> WumpusPercept:
        nbrs = self.neighbors(self.agent_pos)
        stench = (self.agent_pos == self.wumpus or self.wumpus in nbrs) if self.wumpus_alive else False
        breeze = any(n in self.pits for n in nbrs)
        glitter = (not self.has_gold) and (self.agent_pos == self.gold)
        return WumpusPercept(
            stench=stench,
            breeze=breeze,
            glitter=glitter,
            bump=self.last_bump,
            scream=self.last_scream,
        )

    def step(self, action: str) -> tuple[WumpusPercept, int, bool]:
        if not self.alive or self.climbed_out:
            return self.get_percept(), 0, True

        self.last_bump = False
        self.last_scream = False
        self.steps += 1
        delta_score = -1

        if action == "TurnLeft":
            self.dir_idx = (self.dir_idx + 1) % 4
        elif action == "TurnRight":
            self.dir_idx = (self.dir_idx - 1) % 4
        elif action == "Forward":
            dx, dy = DIRS[self.dir_idx]
            nx, ny = self.agent_pos[0] + dx, self.agent_pos[1] + dy
            if 1 <= nx <= self.size and 1 <= ny <= self.size:
                self.agent_pos = (nx, ny)
            else:
                self.last_bump = True
            if self.agent_pos in self.pits or (self.agent_pos == self.wumpus and self.wumpus_alive):
                self.alive = False
                delta_score -= 1000
        elif action == "Grab":
            if self.agent_pos == self.gold and not self.has_gold:
                self.has_gold = True
        elif action == "Shoot":
            if self.has_arrow:
                self.has_arrow = False
                delta_score -= 10
                dx, dy = DIRS[self.dir_idx]
                cx, cy = self.agent_pos
                while 1 <= cx <= self.size and 1 <= cy <= self.size:
                    cx += dx
                    cy += dy
                    if (cx, cy) == self.wumpus and self.wumpus_alive:
                        self.wumpus_alive = False
                        self.last_scream = True
                        break
        elif action == "Climb":
            if self.agent_pos == (1, 1):
                self.climbed_out = True
                if self.has_gold:
                    delta_score += 1000

        self.score += delta_score
        done = (not self.alive) or self.climbed_out
        return self.get_percept(), delta_score, done

    def is_solvable(self) -> bool:
        """Check whether gold is reachable from (1,1) without entering pits."""
        from collections import deque

        if (1, 1) in self.pits or (1, 1) == self.wumpus:
            return False
        if self.gold in self.pits:
            return False
        q = deque([(1, 1)])
        seen = {(1, 1)}
        while q:
            cur = q.popleft()
            if cur == self.gold:
                return True
            for nxt in self.neighbors(cur):
                if nxt not in seen and nxt not in self.pits:
                    seen.add(nxt)
                    q.append(nxt)
        return False
