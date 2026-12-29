"""Module V - Logic and Reasoning (PL, FOL, Unification, Chaining, Resolution, Safety Supervisor)."""

from homeai.m05_logic.backward_chaining import fol_bc_ask
from homeai.m05_logic.fol import FOLKB
from homeai.m05_logic.forward_chaining import fol_fc_ask
from homeai.m05_logic.propositional import (
    is_satisfiable,
    pl_bc_entails,
    pl_fc_entails,
    pl_true,
    to_cnf,
    tt_entails,
)
from homeai.m05_logic.resolution_fol import fol_resolution, fol_to_cnf
from homeai.m05_logic.resolution_pl import pl_resolution
from homeai.m05_logic.safety_rules import BASE_SAFETY_RULES_AND_FACTS, SafetySupervisor
from homeai.m05_logic.sentences import Expr, expr
from homeai.m05_logic.unification import compose_subst, occurs_check, subst, unify, unify_with_trace

__all__ = [
    "BASE_SAFETY_RULES_AND_FACTS",
    "Expr",
    "FOLKB",
    "SafetySupervisor",
    "compose_subst",
    "expr",
    "fol_bc_ask",
    "fol_fc_ask",
    "fol_resolution",
    "fol_to_cnf",
    "is_satisfiable",
    "occurs_check",
    "pl_bc_entails",
    "pl_fc_entails",
    "pl_resolution",
    "pl_true",
    "subst",
    "to_cnf",
    "tt_entails",
    "unify",
    "unify_with_trace",
]
