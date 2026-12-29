"""
Module V (Inferences / Logic) - Propositional Logic: Semantics, TT-Entails, CNF, FC, BC.

Implements:
  (a) Syllabus Module V: Propositional Logic (models, satisfiability, TT-ENTAILS truth-table
      model checking, CNF conversion, Horn-clause forward chaining & backward chaining).
  (b) Plain idea: A propositional KB entails alpha (KB |= alpha) iff alpha is True in every
      truth assignment where KB is True. For Horn clauses (rules with <=1 positive literal),
      forward and backward chaining decide entailment in linear time without full truth tables.
  (c) Complexity: TT-ENTAILS is O(2^n) in number of symbols n; Horn FC/BC are O(|KB|) linear time.
"""

from __future__ import annotations

from collections import deque
from typing import Any

from homeai.m05_logic.sentences import Expr, associate, conjuncts, disjuncts, expr, prop_symbols


def pl_true(sentence: Expr, model: dict[str, bool]) -> bool | None:
    """Evaluate a propositional sentence in `model` (None if missing symbol)."""
    op = sentence.op
    if op == "TRUE":
        return True
    if op == "FALSE":
        return False
    if not sentence.args or op not in {"~", "&", "|", "==>", "<=>"}:
        return model.get(str(sentence))

    if op == "~":
        v = pl_true(sentence.args[0], model)
        return None if v is None else (not v)

    if op == "&":
        result = True
        for arg in sentence.args:
            v = pl_true(arg, model)
            if v is False:
                return False
            if v is None:
                result = None
        return result

    if op == "|":
        result = False
        for arg in sentence.args:
            v = pl_true(arg, model)
            if v is True:
                return True
            if v is None:
                result = None
        return result

    if op == "==>":
        a = pl_true(sentence.args[0], model)
        b = pl_true(sentence.args[1], model)
        if a is False or b is True:
            return True
        if a is True and b is False:
            return False
        return None

    if op == "<=>":
        a = pl_true(sentence.args[0], model)
        b = pl_true(sentence.args[1], model)
        if a is None or b is None:
            return None
        return a == b

    raise ValueError(f"Unsupported PL operator: {op}")


def tt_entails(kb_sentences: list[Expr | str], alpha: Expr | str) -> bool:
    """AIMA TT-ENTAILS: exhaustive truth-table model checking."""
    kb_exprs = [expr(s) for s in kb_sentences]
    alpha_expr = expr(alpha)
    kb = associate("&", kb_exprs)

    symbols = sorted(prop_symbols(kb) | prop_symbols(alpha_expr))

    def tt_check_all(rem_symbols: list[str], model: dict[str, bool]) -> bool:
        if not rem_symbols:
            if pl_true(kb, model):
                return bool(pl_true(alpha_expr, model))
            return True
        p, rest = rem_symbols[0], rem_symbols[1:]
        m_true = dict(model)
        m_true[p] = True
        m_false = dict(model)
        m_false[p] = False
        return tt_check_all(rest, m_true) and tt_check_all(rest, m_false)

    return tt_check_all(symbols, {})


def is_satisfiable(sentence: Expr | str) -> dict[str, bool] | None:
    """Return a satisfying truth assignment if one exists, else None."""
    s = expr(sentence)
    symbols = sorted(prop_symbols(s))

    def backtrack(idx: int, model: dict[str, bool]) -> dict[str, bool] | None:
        val = pl_true(s, model)
        if val is False:
            return None
        if idx == len(symbols):
            return dict(model) if val is True else None
        sym = symbols[idx]
        for b in (True, False):
            model[sym] = b
            res = backtrack(idx + 1, model)
            if res is not None:
                return res
        model.pop(sym, None)
        return None

    return backtrack(0, {})


def eliminate_implications(s: Expr) -> Expr:
    if not s.args or s.op not in {"~", "&", "|", "==>", "<=>"}:
        return s
    args = tuple(eliminate_implications(a) for a in s.args)
    if s.op == "==>":
        return Expr("|", (Expr("~", (args[0],)), args[1]))
    if s.op == "<=>":
        a, b = args
        return Expr("&", (Expr("|", (Expr("~", (a,)), b)), Expr("|", (Expr("~", (b,)), a))))
    return Expr(s.op, args)


def move_not_inward(s: Expr) -> Expr:
    if s.op == "~":
        sub = s.args[0]
        if sub.op == "~":
            return move_not_inward(sub.args[0])
        if sub.op == "&":
            return associate("|", (move_not_inward(Expr("~", (a,))) for a in sub.args))
        if sub.op == "|":
            return associate("&", (move_not_inward(Expr("~", (a,))) for a in sub.args))
        return s
    if not s.args or s.op not in {"&", "|"}:
        return s
    return Expr(s.op, tuple(move_not_inward(a) for a in s.args))


def distribute_and_over_or(s: Expr) -> Expr:
    if s.op == "|":
        a, b = distribute_and_over_or(s.args[0]), distribute_and_over_or(s.args[1])
        if a.op == "&":
            return associate("&", (distribute_and_over_or(Expr("|", (c, b))) for c in conjuncts(a)))
        if b.op == "&":
            return associate("&", (distribute_and_over_or(Expr("|", (a, c))) for c in conjuncts(b)))
        return Expr("|", (a, b))
    if s.op == "&":
        return associate("&", (distribute_and_over_or(a) for a in s.args))
    return s


def to_cnf(sentence: Expr | str) -> list[frozenset[Expr]]:
    """Convert propositional sentence into a list of CNF clauses (frozensets of literals)."""
    s = expr(sentence)
    s = eliminate_implications(s)
    s = move_not_inward(s)
    s = distribute_and_over_or(s)
    clauses: list[frozenset[Expr]] = []
    for c in conjuncts(s):
        lits = frozenset(disjuncts(c))
        # Drop tautological clauses containing P and ~P
        is_tautology = any(
            (lit.op == "~" and lit.args[0] in lits) or (Expr("~", (lit,)) in lits)
            for lit in lits
        )
        if not is_tautology:
            clauses.append(lits)
    return clauses


def pl_fc_entails(kb_sentences: list[Expr | str], query: str | Expr) -> tuple[bool, list[str]]:
    """Propositional Horn-clause Forward Chaining (PL-FC-ENTAILS) with trace."""
    q_str = str(expr(query))
    agenda: deque[str] = deque()
    rules: list[tuple[list[str], str]] = []
    count: dict[int, int] = {}

    for item in kb_sentences:
        s = expr(item)
        if s.op == "==>":
            premises = [str(c) for c in conjuncts(s.args[0])]
            head = str(s.args[1])
            idx = len(rules)
            rules.append((premises, head))
            count[idx] = len(premises)
        else:
            for c in conjuncts(s):
                agenda.append(str(c))

    inferred: set[str] = set()
    trace: list[str] = []

    while agenda:
        p = agenda.popleft()
        if p == q_str:
            trace.append(f"Matched query '{q_str}'.")
            return True, trace
        if p not in inferred:
            inferred.add(p)
            trace.append(f"Fact/Inferred: {p}")
            for idx, (premises, head) in enumerate(rules):
                if p in premises:
                    count[idx] -= 1
                    if count[idx] == 0:
                        trace.append(f"Rule fired: {' & '.join(premises)} ==> {head}")
                        agenda.append(head)

    return False, trace


def pl_bc_entails(kb_sentences: list[Expr | str], query: str | Expr) -> tuple[bool, list[str]]:
    """Propositional Horn-clause Backward Chaining with cycle check & proof tree."""
    q_str = str(expr(query))
    facts: set[str] = set()
    rules_by_head: dict[str, list[list[str]]] = {}

    for item in kb_sentences:
        s = expr(item)
        if s.op == "==>":
            premises = [str(c) for c in conjuncts(s.args[0])]
            head = str(s.args[1])
            rules_by_head.setdefault(head, []).append(premises)
        else:
            for c in conjuncts(s):
                facts.add(str(c))

    trace: list[str] = []

    def prove(goal: str, visiting: set[str]) -> bool:
        if goal in facts:
            trace.append(f"Known fact: {goal}")
            return True
        if goal in visiting:
            return False
        next_visiting = visiting | {goal}
        for premises in rules_by_head.get(goal, []):
            if all(prove(p, next_visiting) for p in premises):
                trace.append(f"Proved {goal} via {' & '.join(premises)} ==> {goal}")
                return True
        return False

    ok = prove(q_str, set())
    return ok, trace
