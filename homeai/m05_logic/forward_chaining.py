"""
Module V (Inferences / Logic) - First-Order Logic Forward Chaining (FOL-FC-ASK).

Implements:
  (a) Syllabus Module V: Forward Chaining in First-Order Logic (FOL-FC-ASK).
  (b) Plain idea: Starting from known ground facts, forward chaining repeatedly checks definite
      rules (P1 & P2 & ... ==> Q). Whenever a variable substitution unifies all premises with
      known facts, the instantiated conclusion Q is added to the KB until a fixed point or the
      target query is matched.
  (c) Complexity: Polynomial in number of facts for bounded predicate arity; guaranteed
      complete for Datalog / function-free definite clauses.
"""

from __future__ import annotations

import itertools
from typing import Iterator

from homeai.m05_logic.sentences import Expr, conjuncts, expr, variables_in
from homeai.m05_logic.unification import Subst, subst, unify


class Standardizer:
    def __init__(self) -> None:
        self.counter = 0

    def standardize_apart(self, e: Expr) -> Expr:
        vars_found = sorted(variables_in(e), key=lambda v: v.op)
        if not vars_found:
            return e
        self.counter += 1
        mapping = {v: Expr(f"{v.op.lstrip('?')}_{self.counter}") for v in vars_found}
        return subst(mapping, e)


def _split_definite_clauses(kb_sentences: list[Expr | str]) -> tuple[list[tuple[list[Expr], Expr]], list[Expr]]:
    rules: list[tuple[list[Expr], Expr]] = []
    facts: list[Expr] = []
    for item in kb_sentences:
        s = expr(item)
        if s.op == "==>":
            rules.append((conjuncts(s.args[0]), s.args[1]))
        else:
            for c in conjuncts(s):
                facts.append(c)
    return rules, facts


def _match_premises(premises: list[Expr], facts_by_op: dict[str, list[Expr]], theta: Subst) -> Iterator[Subst]:
    if not premises:
        yield theta
        return
    first, rest = premises[0], premises[1:]
    first_sub = subst(theta, first)
    for fact in facts_by_op.get(first_sub.op, []):
        u = unify(first_sub, fact, theta)
        if u is not None:
            yield from _match_premises(rest, facts_by_op, u)


def fol_fc_ask(
    kb_sentences: list[Expr | str],
    query: Expr | str,
    *,
    max_iterations: int = 25,
) -> tuple[list[Subst], list[str], list[Expr]]:
    """Run FOL Forward Chaining and return (matching_substitutions, trace, all_derived_facts)."""
    q = expr(query)
    rules, init_facts = _split_definite_clauses(kb_sentences)
    std = Standardizer()

    facts: list[Expr] = []
    fact_set: set[Expr] = set()
    facts_by_op: dict[str, list[Expr]] = {}
    for f in init_facts:
        if f not in fact_set:
            fact_set.add(f)
            facts.append(f)
            facts_by_op.setdefault(f.op, []).append(f)

    trace: list[str] = [f"Initial facts: {len(facts)}, rules: {len(rules)}"]
    std_rules = []
    for prems, head in rules:
        # Standardize rule variables once per rule
        combined = Expr("==>", (Expr("&", tuple(prems)) if len(prems) > 1 else prems[0], head))
        std_r = std.standardize_apart(combined)
        std_rules.append((conjuncts(std_r.args[0]), std_r.args[1]))

    for it in range(max_iterations):
        new_facts: list[Expr] = []
        for premises, head in std_rules:
            for theta in _match_premises(premises, facts_by_op, {}):
                inferred = subst(theta, head)
                if inferred not in fact_set:
                    fact_set.add(inferred)
                    new_facts.append(inferred)
                    facts.append(inferred)
                    facts_by_op.setdefault(inferred.op, []).append(inferred)
                    prem_str = " & ".join(str(subst(theta, p)) for p in premises)
                    trace.append(f"[Iter {it+1}] {prem_str} ==> {inferred}")

        if not new_facts:
            break

    matches: list[Subst] = []
    for fact in facts_by_op.get(q.op, []):
        u = unify(q, fact, {})
        if u is not None:
            # Restrict substitution to query variables
            q_vars = variables_in(q)
            filtered = {v: subst(u, v) for v in q_vars if v in u}
            if filtered not in matches:
                matches.append(filtered)

    return matches, trace, facts
