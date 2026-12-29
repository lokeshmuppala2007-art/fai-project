"""
Module V (Inferences / Logic) - First-Order Logic CNF Conversion & Resolution Refutation.

Implements:
  (a) Syllabus Module V: Inference in FOL & Resolution (implication elimination, inward negation,
      variable standardization, Skolemization, quantifier dropping, CNF distribution, and
      FOL resolution refutation with proof trace).
  (b) Plain idea: Any FOL sentence is converted to Skolemized clausal form. To prove KB |= alpha,
      KB & ~alpha is refuted by resolving pairs of clauses whose complementary literals unify
      via MGU, until the empty clause [] is derived.
  (c) Complexity: Semi-decidable in general FOL; bounded by `max_steps` / unit preference heuristic.
"""

from __future__ import annotations

from homeai.m05_logic.sentences import Expr, associate, conjuncts, disjuncts, expr, variables_in
from homeai.m05_logic.unification import Subst, subst, unify


class _SkolemState:
    def __init__(self) -> None:
        self.skolem_id = 0
        self.var_id = 0

    def next_skolem(self, univ_vars: tuple[Expr, ...]) -> Expr:
        self.skolem_id += 1
        name = f"SK_{self.skolem_id}"
        return Expr(name, univ_vars) if univ_vars else Expr(name)

    def fresh_var(self, base: str) -> Expr:
        self.var_id += 1
        return Expr(f"{base.lstrip('?')}_v{self.var_id}")


def _elim_imp(s: Expr) -> Expr:
    if not s.args:
        return s
    args = tuple(_elim_imp(a) for a in s.args)
    if s.op == "==>":
        return Expr("|", (Expr("~", (args[0],)), args[1]))
    if s.op == "<=>":
        a, b = args
        return Expr("&", (Expr("|", (Expr("~", (a,)), b)), Expr("|", (Expr("~", (b,)), a))))
    return Expr(s.op, args)


def _neg_inward(s: Expr) -> Expr:
    if s.op == "~":
        sub = s.args[0]
        if sub.op == "~":
            return _neg_inward(sub.args[0])
        if sub.op == "&":
            return associate("|", (_neg_inward(Expr("~", (a,))) for a in sub.args))
        if sub.op == "|":
            return associate("&", (_neg_inward(Expr("~", (a,))) for a in sub.args))
        if sub.op == "Forall":
            return Expr("Exists", (sub.args[0], _neg_inward(Expr("~", (sub.args[1],)))))
        if sub.op == "Exists":
            return Expr("Forall", (sub.args[0], _neg_inward(Expr("~", (sub.args[1],)))))
        return s
    if s.op in {"Forall", "Exists"}:
        return Expr(s.op, (s.args[0], _neg_inward(s.args[1])))
    if s.op in {"&", "|"}:
        return Expr(s.op, tuple(_neg_inward(a) for a in s.args))
    return s


def _standardize_quantifiers(s: Expr, env: dict[Expr, Expr], st: _SkolemState) -> Expr:
    if s.op in {"Forall", "Exists"}:
        v = s.args[0]
        fv = st.fresh_var(v.op)
        next_env = dict(env)
        next_env[v] = fv
        return Expr(s.op, (fv, _standardize_quantifiers(s.args[1], next_env, st)))
    if not s.args:
        return env.get(s, s)
    return Expr(s.op, tuple(_standardize_quantifiers(a, env, st) for a in s.args))


def _skolemize_and_drop(s: Expr, univ_vars: tuple[Expr, ...], st: _SkolemState) -> Expr:
    if s.op == "Forall":
        return _skolemize_and_drop(s.args[1], univ_vars + (s.args[0],), st)
    if s.op == "Exists":
        sk = st.next_skolem(univ_vars)
        replaced = subst({s.args[0]: sk}, s.args[1])
        return _skolemize_and_drop(replaced, univ_vars, st)
    if s.op in {"&", "|", "~"}:
        return Expr(s.op, tuple(_skolemize_and_drop(a, univ_vars, st) for a in s.args))
    return s


def _dist_or(s: Expr) -> Expr:
    if s.op == "|":
        a, b = _dist_or(s.args[0]), _dist_or(s.args[1])
        if a.op == "&":
            return associate("&", (_dist_or(Expr("|", (c, b))) for c in conjuncts(a)))
        if b.op == "&":
            return associate("&", (_dist_or(Expr("|", (a, c))) for c in conjuncts(b)))
        return Expr("|", (a, b))
    if s.op == "&":
        return associate("&", (_dist_or(a) for a in s.args))
    return s


def fol_to_cnf(sentence: Expr | str, st: _SkolemState | None = None) -> list[tuple[Expr, ...]]:
    """Convert an arbitrary FOL sentence into CNF clauses (tuples of literals)."""
    sk_state = st or _SkolemState()
    s = expr(sentence)
    s = _elim_imp(s)
    s = _neg_inward(s)
    s = _standardize_quantifiers(s, {}, sk_state)
    # Implicitly treat free lowercase variables as universally quantified for Skolemization
    s = _skolemize_and_drop(s, (), sk_state)
    s = _dist_or(s)
    clauses: list[tuple[Expr, ...]] = []
    for c in conjuncts(s):
        lits = tuple(dict.fromkeys(disjuncts(c)))
        clauses.append(lits)
    return clauses


def _standardize_clause(clause: tuple[Expr, ...], tag: int) -> tuple[Expr, ...]:
    vars_all: set[Expr] = set()
    for lit in clause:
        vars_all |= variables_in(lit)
    if not vars_all:
        return clause
    mapping = {v: Expr(f"{v.op.split('_')[0].lstrip('?')}_r{tag}") for v in vars_all}
    return tuple(subst(mapping, lit) for lit in clause)


def _lit_sign_and_atom(lit: Expr) -> tuple[bool, Expr]:
    return (False, lit.args[0]) if lit.op == "~" else (True, lit)


def fol_resolution(
    kb_sentences: list[Expr | str],
    alpha: Expr | str,
    *,
    max_clauses: int = 800,
) -> tuple[bool, list[str]]:
    """Run FOL Resolution Refutation (`KB & ~alpha |- []`) with proof trace."""
    sk_state = _SkolemState()
    clauses: list[tuple[Expr, ...]] = []
    for s in kb_sentences:
        clauses.extend(fol_to_cnf(s, sk_state))

    # Negate query: if alpha has free variables, treat as existentially queried (standard refutation of Forall~alpha)
    neg_alpha = Expr("~", (expr(alpha),))
    clauses.extend(fol_to_cnf(neg_alpha, sk_state))

    # Deduplicate canonically
    seen_strs: set[tuple[str, ...]] = set()
    unique_clauses: list[tuple[Expr, ...]] = []
    for cl in clauses:
        sig = tuple(sorted(str(x) for x in cl))
        if sig not in seen_strs:
            seen_strs.add(sig)
            unique_clauses.append(cl)
    clauses = unique_clauses

    trace: list[str] = [f"Initial FOL CNF clauses: {len(clauses)} (including negated query ~({alpha}))"]
    tag = 0

    def resolve_pair(c1: tuple[Expr, ...], c2: tuple[Expr, ...]) -> list[tuple[Expr, ...]]:
        nonlocal tag
        tag += 1
        sc1 = _standardize_clause(c1, tag)
        tag += 1
        sc2 = _standardize_clause(c2, tag)
        out: list[tuple[Expr, ...]] = []
        for i, l1 in enumerate(sc1):
            p1, a1 = _lit_sign_and_atom(l1)
            for j, l2 in enumerate(sc2):
                p2, a2 = _lit_sign_and_atom(l2)
                if p1 == p2 or a1.op != a2.op:
                    continue
                theta = unify(a1, a2, {})
                if theta is not None:
                    rem1 = [subst(theta, sc1[k]) for k in range(len(sc1)) if k != i]
                    rem2 = [subst(theta, sc2[k]) for k in range(len(sc2)) if k != j]
                    merged = tuple(dict.fromkeys(rem1 + rem2))
                    out.append(merged)
        return out

    idx_start = 0
    while len(clauses) < max_clauses:
        new_clauses: list[tuple[Expr, ...]] = []
        n = len(clauses)
        # Prioritize shorter clauses (unit-preference heuristic)
        order = sorted(range(n), key=lambda k: len(clauses[k]))
        for pos_i, i in enumerate(order):
            for j in order[pos_i + 1 :]:
                if i < idx_start and j < idx_start:
                    continue
                resolvents = resolve_pair(clauses[i], clauses[j])
                for res in resolvents:
                    if len(res) == 0:
                        trace.append(
                            f"Resolved ({' | '.join(str(x) for x in clauses[i])}) + "
                            f"({' | '.join(str(x) for x in clauses[j])}) => [] (REFUTATION COMPLETE)"
                        )
                        return True, trace
                    sig = tuple(sorted(str(x) for x in res))
                    if sig not in seen_strs:
                        seen_strs.add(sig)
                        new_clauses.append(res)
                        trace.append(
                            f"Derived clause ({' | '.join(str(x) for x in res)})"
                        )
                        if len(clauses) + len(new_clauses) >= max_clauses:
                            break
            if len(clauses) + len(new_clauses) >= max_clauses:
                break

        if not new_clauses:
            trace.append("No new resolvents produced; query not entailed.")
            return False, trace
        idx_start = len(clauses)
        clauses.extend(new_clauses)

    trace.append("Max clause limit reached.")
    return False, trace
