"""
Module V (Inferences / Logic) - First-Order Knowledge Base wrapper.

Implements:
  (a) Syllabus Module V: First-Order Logic KB interface (`tell`, `retract`, `ask`).
  (b) Plain idea: Encapsulates rules and facts and lets callers query using forward chaining,
      backward chaining, or resolution under one consistent API.
  (c) Complexity: Delegates to `fol_fc_ask`, `fol_bc_ask`, or `fol_resolution`.
"""

from __future__ import annotations

from homeai.m05_logic.backward_chaining import fol_bc_ask
from homeai.m05_logic.forward_chaining import fol_fc_ask
from homeai.m05_logic.resolution_fol import fol_resolution
from homeai.m05_logic.sentences import Expr, expr
from homeai.m05_logic.unification import Subst


class FOLKB:
    """Mutable First-Order Logic Knowledge Base."""

    def __init__(self, initial_sentences: list[Expr | str] | None = None) -> None:
        self.clauses: list[Expr] = []
        for s in initial_sentences or []:
            self.tell(s)

    def tell(self, sentence: Expr | str) -> None:
        e = expr(sentence)
        if e not in self.clauses:
            self.clauses.append(e)

    def retract(self, sentence: Expr | str) -> bool:
        e = expr(sentence)
        if e in self.clauses:
            self.clauses.remove(e)
            return True
        return False

    def ask_fc(self, query: Expr | str) -> tuple[list[Subst], list[str]]:
        answers, trace, _ = fol_fc_ask(self.clauses, query)
        return answers, trace

    def ask_bc(self, query: Expr | str) -> tuple[list[Subst], list[str]]:
        return fol_bc_ask(self.clauses, query)

    def ask_resolution(self, query: Expr | str) -> tuple[bool, list[str]]:
        return fol_resolution(self.clauses, query)

    def ask(self, query: Expr | str, method: str = "bc") -> tuple[bool, list[Subst], list[str]]:
        m = method.lower().strip()
        if m == "fc":
            ans, trace = self.ask_fc(query)
            return len(ans) > 0, ans, trace
        if m == "resolution":
            ok, trace = self.ask_resolution(query)
            return ok, ([{}] if ok else []), trace
        ans, trace = self.ask_bc(query)
        return len(ans) > 0, ans, trace
