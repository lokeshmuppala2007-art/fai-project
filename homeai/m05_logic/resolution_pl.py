"""
Module V (Inferences / Logic) - Propositional Resolution Refutation.

Implements:
  (a) Syllabus Module V: Resolution (PL-RESOLUTION refutation over CNF clauses).
  (b) Plain idea: To prove KB |= alpha, assert KB & ~alpha in Conjunctive Normal Form (CNF)
      and repeatedly resolve clause pairs containing complementary literals (L and ~L). If
      the empty clause is derived, a contradiction is reached and KB |= alpha is proved.
  (c) Complexity: Exponential worst-case in number of clauses, sound and refutation-complete.
"""

from __future__ import annotations

from homeai.m05_logic.propositional import to_cnf
from homeai.m05_logic.sentences import Expr, expr


def _negate_lit(lit: Expr) -> Expr:
    return lit.args[0] if lit.op == "~" else Expr("~", (lit,))


def _pl_resolve(ci: frozenset[Expr], cj: frozenset[Expr]) -> list[frozenset[Expr]]:
    resolvents: list[frozenset[Expr]] = []
    for li in ci:
        comp = _negate_lit(li)
        if comp in cj:
            merged = (ci - {li}) | (cj - {comp})
            # Skip tautologies
            if not any(_negate_lit(m) in merged for m in merged):
                resolvents.append(frozenset(merged))
    return resolvents


def _clause_str(clause: frozenset[Expr]) -> str:
    if not clause:
        return "EMPTY_CLAUSE []"
    return " | ".join(sorted(str(lit) for lit in clause))


def pl_resolution(
    kb_sentences: list[Expr | str],
    alpha: Expr | str,
    max_clauses: int = 2000,
) -> tuple[bool, list[str]]:
    """Run PL-RESOLUTION refutation to decide whether `kb_sentences |= alpha`."""
    clauses: set[frozenset[Expr]] = set()
    for s in kb_sentences:
        clauses.update(to_cnf(s))
    neg_alpha = Expr("~", (expr(alpha),))
    clauses.update(to_cnf(neg_alpha))

    trace: list[str] = [f"Initial clauses ({len(clauses)}), including ~({alpha})"]
    new_clauses: set[frozenset[Expr]] = set()

    while len(clauses) < max_clauses:
        clause_list = list(clauses)
        n = len(clause_list)
        for i in range(n):
            for j in range(i + 1, n):
                resolvents = _pl_resolve(clause_list[i], clause_list[j])
                for res in resolvents:
                    if len(res) == 0:
                        trace.append(
                            f"Resolved ({_clause_str(clause_list[i])}) + ({_clause_str(clause_list[j])}) => [] (contradiction!)"
                        )
                        return True, trace
                    if res not in clauses and res not in new_clauses:
                        trace.append(
                            f"Resolved ({_clause_str(clause_list[i])}) + ({_clause_str(clause_list[j])}) => ({_clause_str(res)})"
                        )
                    new_clauses.add(res)

        if new_clauses.issubset(clauses):
            trace.append("Fixed point reached without empty clause; not entailed.")
            return False, trace
        clauses |= new_clauses
        new_clauses.clear()

    trace.append("Clause limit reached without deriving contradiction.")
    return False, trace
