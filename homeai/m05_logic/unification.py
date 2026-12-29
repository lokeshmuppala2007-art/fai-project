"""
Module V (Inferences / Logic) - First-Order Logic Unification with Occurs Check.

Implements:
  (a) Syllabus Module V: Unification (UNIFY, occurs-check, substitution application & composition).
  (b) Plain idea: Unification finds a variable substitution theta that makes two first-order
      expressions structurally identical, e.g. Loves(x, Apple) and Loves(Asha, y) unify under
      {x: Asha, y: Apple}. An occurs-check prevents cyclic bindings like {x: F(x)}.
  (c) Complexity: O(N) time/space with DAG representation; polynomial/worst-case exponential if
      large nested terms expand without DAG sharing.
"""

from __future__ import annotations

from typing import Any

from homeai.m05_logic.sentences import Expr, is_variable

Subst = dict[Expr, Expr]


def occurs_check(var: Expr, term: Expr, theta: Subst) -> bool:
    """Return True if `var` occurs anywhere inside `term` under `theta`."""
    if var == term:
        return True
    if is_variable(term) and term in theta:
        return occurs_check(var, theta[term], theta)
    if isinstance(term, Expr) and term.args:
        return any(occurs_check(var, arg, theta) for arg in term.args)
    return False


def unify_var(var: Expr, x: Expr, theta: Subst) -> Subst | None:
    if var in theta:
        return unify(theta[var], x, theta)
    if is_variable(x) and x in theta:
        return unify(var, theta[x], theta)
    if occurs_check(var, x, theta):
        return None
    new_theta = dict(theta)
    new_theta[var] = x
    return new_theta


def unify(x: Any, y: Any, theta: Subst | None = None) -> Subst | None:
    """AIMA UNIFY algorithm with occurs check."""
    if theta is None:
        theta = {}
    if theta is None:
        return None
    if x == y:
        return theta
    if isinstance(x, Expr) and is_variable(x):
        return unify_var(x, y, theta)
    if isinstance(y, Expr) and is_variable(y):
        return unify_var(y, x, theta)
    if isinstance(x, Expr) and isinstance(y, Expr) and x.op == y.op and len(x.args) == len(y.args):
        if not x.args and not y.args:
            return theta if x.op == y.op else None
        cur = theta
        for a, b in zip(x.args, y.args):
            cur = unify(a, b, cur)
            if cur is None:
                return None
        return cur
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)) and len(x) == len(y):
        cur = theta
        for a, b in zip(x, y):
            cur = unify(a, b, cur)
            if cur is None:
                return None
        return cur
    return None


def subst(theta: Subst, x: Expr) -> Expr:
    """Apply substitution `theta` recursively (resolving chained variable bindings)."""
    if is_variable(x):
        seen: set[Expr] = set()
        cur = x
        while is_variable(cur) and cur in theta and cur not in seen:
            seen.add(cur)
            cur = theta[cur]
        if cur != x:
            return subst(theta, cur)
        return cur
    if not x.args:
        return x
    return Expr(x.op, tuple(subst(theta, arg) for arg in x.args))


def compose_subst(s1: Subst, s2: Subst) -> Subst:
    """Compose substitutions so subst(compose(s1, s2), e) == subst(s2, subst(s1, e))."""
    composed = {var: subst(s2, val) for var, val in s1.items()}
    for var, val in s2.items():
        if var not in composed:
            composed[var] = val
    return composed


def unify_with_trace(x: Expr, y: Expr) -> tuple[Subst | None, list[str]]:
    """Run UNIFY while recording readable step-by-step unification trace."""
    steps: list[str] = [f"Unifying {x} with {y}"]
    res = unify(x, y, {})
    if res is None:
        steps.append("Unification FAILED (symbol mismatch, arity mismatch, or occurs-check failure).")
    else:
        formatted = ", ".join(f"{k} -> {subst(res, v)}" for k, v in res.items()) or "{}"
        steps.append(f"Unification SUCCEEDED with MGU: {{{formatted}}}")
    return res, steps
