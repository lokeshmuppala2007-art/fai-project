"""
Module V (Inferences / Logic) - Propositional & First-Order Logic Sentence AST & Parser.

Implements:
  (a) Syllabus Module V: Introduction to Logic and Reasoning (syntax and AST representation
      of propositional and first-order logic sentences).
  (b) Plain idea: Logical formulas like "Occupied(x) & Dark(x) ==> NeedsLight(x)" are tokenized
      and parsed into immutable expression trees (`Expr`) of connectives (`~`, `&`, `|`, `==>`,
      `<=>`), quantifiers (`Forall`, `Exists`), predicates, functions, constants, and variables.
  (c) Complexity: O(L) recursive-descent parsing for a formula of token length L.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable


@dataclass(frozen=True)
class Expr:
    """Immutable AST node representing a logical sentence or term."""

    op: str
    args: tuple[Expr, ...] = ()

    def __repr__(self) -> str:
        if not self.args:
            return self.op
        if self.op == "~" and len(self.args) == 1:
            inner = self.args[0]
            if inner.op in {"&", "|", "==>", "<=>"}:
                return f"~({inner})"
            return f"~{inner}"
        if self.op in {"&", "|", "==>", "<=>"} and len(self.args) == 2:
            left = f"({self.args[0]})" if self.args[0].op in {"==>", "<=>"} and self.op in {"&", "|"} else str(self.args[0])
            right = f"({self.args[1]})" if self.args[1].op in {"==>", "<=>"} and self.op in {"&", "|"} else str(self.args[1])
            return f"{left} {self.op} {right}"
        if self.op in {"Forall", "Exists"} and len(self.args) == 2:
            return f"{self.op} {self.args[0]} {self.args[1]}"
        return f"{self.op}({', '.join(str(a) for a in self.args)})"

    def __and__(self, other: Expr) -> Expr:
        return Expr("&", (self, other))

    def __or__(self, other: Expr) -> Expr:
        return Expr("|", (self, other))

    def __invert__(self) -> Expr:
        return Expr("~", (self,))


def is_symbol(s: str) -> bool:
    return bool(s) and (s[0].isalpha() or s[0] == "_")


_VAR_RE = re.compile(r"^(?:\?[A-Za-z_][A-Za-z0-9_]*|[a-z](?:_(?:v|r)?\d+)?)$")


def is_variable(e: Expr) -> bool:
    """By convention: '?name', single lowercase letters (x, y, r, d), or standardized forms (x_1, x_v1) are FOL variables.

    Multi-letter identifiers like device IDs ('oven_stove', 'ac_living') and Capitalized symbols are constants.
    """
    if not isinstance(e, Expr) or e.args:
        return False
    return bool(_VAR_RE.match(e.op))


def is_constant(e: Expr) -> bool:
    return isinstance(e, Expr) and not e.args and not is_variable(e)


def is_prop_symbol(op: str) -> bool:
    return op not in {"~", "&", "|", "==>", "<=>", "Forall", "Exists"}


def prop_symbols(e: Expr) -> set[str]:
    """Return all propositional / atomic symbol names in a PL expression."""
    if not e.args:
        return {e.op} if e.op not in {"TRUE", "FALSE"} else set()
    if is_prop_symbol(e.op) and e.op not in {"Forall", "Exists"}:
        return {str(e)}
    res: set[str] = set()
    for arg in e.args:
        res |= prop_symbols(arg)
    return res


def variables_in(e: Expr) -> set[Expr]:
    if is_variable(e):
        return {e}
    out: set[Expr] = set()
    for arg in e.args:
        out |= variables_in(arg)
    return out


def disjuncts(e: Expr) -> list[Expr]:
    return disjuncts(e.args[0]) + disjuncts(e.args[1]) if e.op == "|" else [e]


def conjuncts(e: Expr) -> list[Expr]:
    return conjuncts(e.args[0]) + conjuncts(e.args[1]) if e.op == "&" else [e]


def associate(op: str, args: Iterable[Expr]) -> Expr:
    items = list(args)
    if not items:
        return Expr("TRUE") if op == "&" else Expr("FALSE")
    res = items[0]
    for item in items[1:]:
        res = Expr(op, (res, item))
    return res


_TOKEN_RE = re.compile(r"\s*(<=>|==>|[()~&|,]|[A-Za-z_?][A-Za-z0-9_]*)\s*")


class _Parser:
    def __init__(self, text: str) -> None:
        self.tokens = [m.group(1) for m in _TOKEN_RE.finditer(text)]
        joined = "".join(self.tokens)
        stripped = re.sub(r"\s+", "", text)
        if joined != stripped:
            raise ValueError(f"Syntax error tokenizing logic formula: {text!r}")
        self.pos = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self, expected: str | None = None) -> str:
        tok = self.peek()
        if tok is None:
            raise ValueError("Unexpected end of logic formula.")
        if expected is not None and tok != expected:
            raise ValueError(f"Expected '{expected}', got '{tok}'.")
        self.pos += 1
        return tok

    def parse(self) -> Expr:
        res = self.parse_iff()
        if self.peek() is not None:
            raise ValueError(f"Unexpected trailing token '{self.peek()}'")
        return res

    def parse_iff(self) -> Expr:
        left = self.parse_implies()
        while self.peek() == "<=>":
            self.consume("<=>")
            right = self.parse_implies()
            left = Expr("<=>", (left, right))
        return left

    def parse_implies(self) -> Expr:
        left = self.parse_or()
        if self.peek() == "==>":
            self.consume("==>")
            right = self.parse_implies()
            return Expr("==>", (left, right))
        return left

    def parse_or(self) -> Expr:
        left = self.parse_and()
        while self.peek() == "|":
            self.consume("|")
            right = self.parse_and()
            left = Expr("|", (left, right))
        return left

    def parse_and(self) -> Expr:
        left = self.parse_unary()
        while self.peek() == "&":
            self.consume("&")
            right = self.parse_unary()
            left = Expr("&", (left, right))
        return left

    def parse_unary(self) -> Expr:
        tok = self.peek()
        if tok == "~":
            self.consume("~")
            return Expr("~", (self.parse_unary(),))
        if tok in {"Forall", "Exists"}:
            q = self.consume()
            var_name = self.consume()
            body = self.parse_unary()
            return Expr(q, (Expr(var_name), body))
        return self.parse_primary()

    def parse_primary(self) -> Expr:
        tok = self.peek()
        if tok == "(":
            self.consume("(")
            inner = self.parse_iff()
            self.consume(")")
            return inner
        name = self.consume()
        if self.peek() == "(":
            self.consume("(")
            args: list[Expr] = []
            if self.peek() != ")":
                args.append(self.parse_iff())
                while self.peek() == ",":
                    self.consume(",")
                    args.append(self.parse_iff())
            self.consume(")")
            return Expr(name, tuple(args))
        return Expr(name)


def expr(text: str | Expr) -> Expr:
    """Parse a string formula into an Expr AST (or return existing Expr)."""
    if isinstance(text, Expr):
        return text
    return _Parser(text).parse()
