"""
Module V (Inferences / Logic) - First-Order Logic Backward Chaining (FOL-BC-ASK).

Implements:
  (a) Syllabus Module V: Backward Chaining in First-Order Logic (FOL-BC-ASK).
  (b) Plain idea: Starting from a query goal, backward chaining finds rules whose head
      unifies with the goal and recursively proves each premise subgoal using generators of
      variable substitutions—producing concise goal-directed proof trees for "Why?" questions.
  (c) Complexity: Visits only rules relevant to the query; worst-case exponential with depth
      bound, linear on acyclic Horn chains.
"""

from __future__ import annotations

from typing import Iterator

from homeai.m05_logic.forward_chaining import Standardizer, _split_definite_clauses
from homeai.m05_logic.sentences import Expr, expr, variables_in
from homeai.m05_logic.unification import Subst, subst, unify


def fol_bc_ask(
    kb_sentences: list[Expr | str],
    query: Expr | str,
    *,
    max_depth: int = 12,
) -> tuple[list[Subst], list[str]]:
    """Run FOL Backward Chaining (generator-based) returning (answers, proof_trace)."""
    q = expr(query)
    rules, facts = _split_definite_clauses(kb_sentences)
    facts_by_op: dict[str, list[Expr]] = {}
    for f in facts:
        facts_by_op.setdefault(f.op, []).append(f)

    rules_by_op: dict[str, list[tuple[list[Expr], Expr]]] = {}
    for prems, head in rules:
        rules_by_op.setdefault(head.op, []).append((prems, head))

    std = Standardizer()
    trace: list[str] = []

    def bc_or(goal: Expr, theta: Subst, depth: int, stack: set[Expr]) -> Iterator[Subst]:
        goal_sub = subst(theta, goal)
        if depth > max_depth or goal_sub in stack:
            return
        next_stack = stack | {goal_sub}

        # Check matching facts
        for fact in facts_by_op.get(goal_sub.op, []):
            u = unify(fact, goal_sub, theta)
            if u is not None:
                trace.append(f"Fact matches {goal_sub}: {fact}")
                yield u

        # Check matching rules
        for prems, head in rules_by_op.get(goal_sub.op, []):
            # Standardize rule apart
            rule_expr = Expr("==>", (Expr("&", tuple(prems)) if len(prems) > 1 else prems[0], head))
            std_rule = std.standardize_apart(rule_expr)
            std_head = std_rule.args[1]
            std_prems = list(std_rule.args[0].args) if std_rule.args[0].op == "&" else [std_rule.args[0]]
            # Flatten nested '&' if any
            from homeai.m05_logic.sentences import conjuncts
            std_prems = conjuncts(std_rule.args[0])

            u = unify(std_head, goal_sub, theta)
            if u is not None:
                for theta_prime in bc_and(std_prems, u, depth + 1, next_stack):
                    trace.append(
                        f"Derived {subst(theta_prime, std_head)} from "
                        f"{' & '.join(str(subst(theta_prime, p)) for p in std_prems)}"
                    )
                    yield theta_prime

    def bc_and(goals: list[Expr], theta: Subst, depth: int, stack: set[Expr]) -> Iterator[Subst]:
        if theta is None:
            return
        if not goals:
            yield theta
            return
        first, rest = goals[0], goals[1:]
        for theta_prime in bc_or(subst(theta, first), theta, depth, stack):
            yield from bc_and(rest, theta_prime, depth, stack)

    q_vars = variables_in(q)
    answers: list[Subst] = []
    for theta_ans in bc_or(q, {}, 0, set()):
        projected = {v: subst(theta_ans, v) for v in q_vars if v in theta_ans}
        if projected not in answers:
            answers.append(projected)

    return answers, trace
