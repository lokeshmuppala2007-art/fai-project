"""
Module VII (State Space Planning) - Partial-Order Planning (POP).

Implements:
  (a) Syllabus Module VII: Partial-Order Planning (actions, ordering constraints, causal links,
      open preconditions, threat resolution via promotion/demotion, DAG & linearizations).
  (b) Plain idea: Instead of committing prematurely to a total ordering of independent actions
      (like turning off living-room light vs closing blinds), POP constructs a partially ordered
      DAG with causal links `A --(p)--> B` and resolves conflicts ("threats") only when an
      action could clobber a protected condition.
  (c) Complexity: Produces least-commitment plans and all valid topological linearizations.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Any

from homeai.m07_planning.strips import GroundAction, Literal, PlanResult, PlanningProblem


@dataclass(frozen=True)
class CausalLink:
    producer_id: int
    condition: Literal
    consumer_id: int

    def __str__(self) -> str:
        return f"S{self.producer_id} --[{self.condition}]--> S{self.consumer_id}"


@dataclass
class POPPlan:
    steps: dict[int, GroundAction] = field(default_factory=dict)
    orderings: set[tuple[int, int]] = field(default_factory=set)
    causal_links: list[CausalLink] = field(default_factory=list)
    open_preconds: list[tuple[int, Literal]] = field(default_factory=list)

    def copy(self) -> POPPlan:
        return POPPlan(
            steps=dict(self.steps),
            orderings=set(self.orderings),
            causal_links=list(self.causal_links),
            open_preconds=list(self.open_preconds),
        )

    def add_ordering(self, a: int, b: int) -> bool:
        """Add ordering a < b if it keeps the partial-order graph acyclic."""
        if a == b:
            return False
        if (a, b) in self.orderings:
            return True
        if self._reaches(b, a):
            return False
        self.orderings.add((a, b))
        return True

    def _reaches(self, src: int, dst: int) -> bool:
        if src == dst:
            return True
        adj: dict[int, list[int]] = {}
        for u, v in self.orderings:
            adj.setdefault(u, []).append(v)
        q = deque([src])
        seen = {src}
        while q:
            cur = q.popleft()
            for nxt in adj.get(cur, []):
                if nxt == dst:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        return False

    def is_before(self, a: int, b: int) -> bool:
        return self._reaches(a, b)

    def find_threats(self) -> list[tuple[int, CausalLink]]:
        threats: list[tuple[int, CausalLink]] = []
        for link in self.causal_links:
            for sid, act in self.steps.items():
                if sid == link.producer_id or sid == link.consumer_id:
                    continue
                if link.condition in act.del_eff:
                    if not self.is_before(sid, link.producer_id) and not self.is_before(link.consumer_id, sid):
                        threats.append((sid, link))
        return threats

    def linearizations(self, limit: int = 8) -> list[list[GroundAction]]:
        """Enumerate up to `limit` valid topological linearizations excluding Start/Finish."""
        real_ids = [sid for sid in self.steps if sid not in (0, 1)]
        indeg = {sid: 0 for sid in self.steps}
        adj: dict[int, list[int]] = {sid: [] for sid in self.steps}
        for u, v in self.orderings:
            if u in self.steps and v in self.steps:
                adj[u].append(v)
                indeg[v] += 1

        results: list[list[GroundAction]] = []

        def backtrack(path: list[int], cur_indeg: dict[int, int]) -> None:
            if len(results) >= limit:
                return
            if len(path) == len(self.steps):
                results.append([self.steps[s] for s in path if s not in (0, 1)])
                return
            ready = sorted(s for s, d in cur_indeg.items() if d == 0 and s not in path)
            for nxt in ready:
                nxt_indeg = dict(cur_indeg)
                for v in adj[nxt]:
                    nxt_indeg[v] -= 1
                backtrack(path + [nxt], nxt_indeg)

        backtrack([], indeg)
        return results


def partial_order_plan(problem: PlanningProblem, max_steps: int = 30) -> PlanResult:
    """Solve `problem` using Partial-Order Planning with promotion/demotion threat resolution."""
    t0 = time.perf_counter()
    start_act = GroundAction("Start", frozenset(), frozenset(), problem.initial_state, frozenset())
    finish_act = GroundAction("Finish", problem.goal_pos, frozenset(), frozenset(), frozenset())

    init_plan = POPPlan(
        steps={0: start_act, 1: finish_act},
        orderings={(0, 1)},
        causal_links=[],
        open_preconds=[(1, g) for g in sorted(problem.goal_pos, key=str)],
    )
    nodes_expanded = 0

    def resolve_threats(plan: POPPlan) -> list[POPPlan]:
        threats = plan.find_threats()
        if not threats:
            return [plan]
        threat_id, link = threats[0]
        branches: list[POPPlan] = []
        # Demotion: threat < producer
        if link.producer_id != 0:
            p_dem = plan.copy()
            if p_dem.add_ordering(threat_id, link.producer_id):
                branches.extend(resolve_threats(p_dem))
        # Promotion: consumer < threat
        if link.consumer_id != 1:
            p_prom = plan.copy()
            if p_prom.add_ordering(link.consumer_id, threat_id):
                branches.extend(resolve_threats(p_prom))
        return branches

    def search(plan: POPPlan, next_id: int) -> POPPlan | None:
        nonlocal nodes_expanded
        nodes_expanded += 1
        if not plan.open_preconds:
            return plan if not plan.find_threats() else None
        if len(plan.steps) > max_steps:
            return None

        need_id, cond = plan.open_preconds[0]
        rest_open = plan.open_preconds[1:]

        # 1. Try reusing an existing step (prefer Start or existing step to keep plan compact)
        for prod_id, prod_act in sorted(plan.steps.items()):
            if prod_id == need_id or prod_id == 1:
                continue
            if cond in prod_act.add_eff:
                cand = plan.copy()
                cand.open_preconds = list(rest_open)
                if cand.add_ordering(prod_id, need_id):
                    cand.causal_links.append(CausalLink(prod_id, cond, need_id))
                    for resolved in resolve_threats(cand):
                        sol = search(resolved, next_id)
                        if sol is not None:
                            return sol

        # 2. Try adding a new ground action achieving `cond`
        for act in problem.actions:
            if cond in act.add_eff:
                cand = plan.copy()
                cand.open_preconds = list(rest_open)
                new_sid = next_id
                cand.steps[new_sid] = act
                cand.add_ordering(0, new_sid)
                cand.add_ordering(new_sid, 1)
                if not cand.add_ordering(new_sid, need_id):
                    continue
                cand.causal_links.append(CausalLink(new_sid, cond, need_id))
                for p in sorted(act.pre_pos, key=str):
                    cand.open_preconds.append((new_sid, p))
                for resolved in resolve_threats(cand):
                    sol = search(resolved, next_id + 1)
                    if sol is not None:
                        return sol

        return None

    final_plan = search(init_plan, 2)
    if final_plan is None:
        return PlanResult(
            planner="POP",
            found=False,
            nodes_expanded=nodes_expanded,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    lins = final_plan.linearizations(limit=8)
    first_lin = lins[0] if lins else []
    step_labels = {sid: act.name for sid, act in final_plan.steps.items()}
    return PlanResult(
        planner="POP",
        found=True,
        actions=first_lin,
        plan_length=len(first_lin),
        nodes_expanded=nodes_expanded,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        details={
            "steps": step_labels,
            "orderings": sorted(final_plan.orderings),
            "causal_links": [str(c) for c in final_plan.causal_links],
            "unresolved_threats": final_plan.find_threats(),
            "linearizations": [[a.name for a in lin] for lin in lins],
            "pop_plan": final_plan,
        },
    )
