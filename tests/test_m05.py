"""Acceptance and property tests for Module V: Propositional & First-Order Logic Inference."""

from homeai.core.types import CandidateAction, SafetyVerdict
from homeai.m05_logic import (
    BASE_SAFETY_RULES_AND_FACTS,
    FOLKB,
    SafetySupervisor,
    expr,
    fol_bc_ask,
    fol_fc_ask,
    fol_resolution,
    pl_bc_entails,
    pl_fc_entails,
    pl_resolution,
    subst,
    tt_entails,
    unify,
)


def test_propositional_logic_modus_ponens_cnf_and_resolution():
    kb = ["P", "P ==> Q", "Q & R ==> S", "R"]
    assert tt_entails(kb, "Q")
    assert tt_entails(kb, "S")
    assert not tt_entails(kb, "Z")

    ok_fc, _ = pl_fc_entails(kb, "S")
    ok_bc, _ = pl_bc_entails(kb, "S")
    assert ok_fc and ok_bc

    proved, proof = pl_resolution(kb, "S")
    assert proved and len(proof) >= 2
    disproved, _ = pl_resolution(kb, "Z")
    assert not disproved


def test_unification_and_occurs_check():
    t1 = unify(expr("Knows(John, x)"), expr("Knows(John, Jane)"))
    assert t1 is not None and t1[expr("x")] == expr("Jane")

    t2 = unify(expr("Knows(John, x)"), expr("Knows(y, Mother(y))"))
    assert t2 is not None
    assert subst(t2, expr("x")) == expr("Mother(John)")

    # Incompatible predicates / arities fail
    assert unify(expr("P(x)"), expr("Q(x)")) is None
    assert unify(expr("P(x, y)"), expr("P(A)")) is None

    # Occurs check rejects cyclic binding x = F(x)
    assert unify(expr("x"), expr("F(x)")) is None
    assert unify(expr("P(x, G(x))"), expr("P(y, y)")) is None


def test_fol_west_criminal_and_socrates():
    # Classic AIMA West criminal Horn KB
    west_kb = [
        "American(x) & Weapon(y) & Sells(x, y, z) & Hostile(z) ==> Criminal(x)",
        "Owns(Nono, M1)",
        "Missile(M1)",
        "Missile(x) & Owns(Nono, x) ==> Sells(West, x, Nono)",
        "Missile(x) ==> Weapon(x)",
        "Enemy(x, America) ==> Hostile(x)",
        "American(West)",
        "Enemy(Nono, America)",
    ]
    ans_fc, _, _ = fol_fc_ask(west_kb, "Criminal(x)")
    ans_bc, _ = fol_bc_ask(west_kb, "Criminal(x)")
    assert {expr("x"): expr("West")} in ans_fc
    assert ans_fc == ans_bc

    # Classic Socrates syllogism via FOL Resolution (with explicit Forall quantifier!)
    soc_kb = [
        "Forall x (Human(x) ==> Mortal(x))",
        "Human(Socrates)",
    ]
    proved, trace = fol_resolution(soc_kb, "Mortal(Socrates)")
    assert proved and len(trace) >= 2
    not_proved, _ = fol_resolution(soc_kb, "Mortal(Zeus)")
    assert not not_proved

    # Forward chaining and backward chaining agree on FOLKB
    kb = FOLKB(west_kb)
    ok_fc, a_fc, _ = kb.ask("Hostile(z)", method="fc")
    ok_bc, a_bc, _ = kb.ask("Hostile(z)", method="bc")
    assert ok_fc and ok_bc and a_fc == a_bc


def test_safety_supervisor_rules_veto_and_queries(sim):
    assert len(BASE_SAFETY_RULES_AND_FACTS) >= 40
    sup = SafetySupervisor()
    percept = sim.reset(seed=42)

    # Normal kitchen check
    safe_q = sup.answer_natural_query("Is the kitchen safe?", percept)
    assert safe_q["is_safe"] is True

    # Trigger gas leak in Kitchen -> SafetySupervisor vetoes turning on oven_stove
    sim.trigger_event("gas_leak", "Kitchen")
    gas_percept = sim.step()[0]
    decision = sup.check_action(CandidateAction("oven_stove", "turn_on", user_confirmed=True), gas_percept)
    assert decision is not None
    assert decision.verdict == SafetyVerdict.VETO
    assert len(decision.proof_trace) > 0

    unsafe_q = sup.answer_natural_query("Is the kitchen safe?", gas_percept)
    assert unsafe_q["is_safe"] is False

    away_q = sup.answer_natural_query("Which devices must be off when nobody is home?", percept)
    assert "oven_stove" in away_q["devices"]

    heater_q = sup.answer_natural_query("Why is the heater off?", percept)
    assert "proof" in heater_q and len(heater_q["proof"]) >= 1
