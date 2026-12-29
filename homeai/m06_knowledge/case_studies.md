# Case Studies of Knowledge-Based Systems (Module VI)

This document examines four classic and modern Knowledge-Based Systems (KBS), comparing their knowledge representations, strengths, limitations, and the design lessons adopted inside **HomeMind**.

---

## 1. MYCIN (Stanford, 1970s — Medical Diagnosis)
- **Purpose:** Diagnose bacterial blood infections (bacteremia, meningitis) and recommend antibiotic dosages tailored to patient weight and allergies.
- **Knowledge Representation Used:** ~450–600 production rules (`IF premise THEN conclusion`) augmented with **Certainty Factors (CF)** in `[-1, +1]` to handle uncertain evidence, paired with goal-directed **backward chaining**.
- **Strengths:**
  - Modular rule base: domain experts could inspect, add, or refine rules independently.
  - Built-in explanation facility (`WHY` and `HOW` traces) showing the exact rule chain used for a diagnosis.
- **Limitations:**
  - Certainty factors lacked full probabilistic semantics (unlike Bayesian networks in Module VIII).
  - Knowledge acquisition bottleneck; brittle outside its narrow bacteremia domain.
- **What HomeMind Borrows:**
  - Backward-chaining `"Why?"` proof explanations in `homeai/m05_logic/safety_rules.py` and symptom-to-diagnosis rules with confidence scores in `homeai/m06_knowledge/troubleshooter.py` (while upgrading uncertainty handling to formal Bayesian Networks in Module VIII).

---

## 2. XCON / R1 (DEC & CMU, 1980s — Computer Configuration)
- **Purpose:** Automatically validate and configure VAX minicomputer hardware orders (cables, power supplies, backplanes, cabinets) with zero missing or incompatible parts.
- **Knowledge Representation Used:** Thousands of production rules executed via **forward chaining** (OPS5 / Rete match algorithm) over working memory elements.
- **Strengths:**
  - Saved Digital Equipment Corporation tens of millions of dollars annually and scaled to >10,000 rules.
  - Ideal for constructive configuration tasks where data/component additions trigger cascading compatibility checks.
- **Limitations:**
  - High rule-maintenance burden as product lines changed rapidly; rules interacting implicitly could create unexpected conflicts.
- **What HomeMind Borrows:**
  - Data-driven forward chaining (`fol_fc_ask`) when new sensor percepts arrive to derive cascading safety hazards (`GasLeak & Spark ==> Hazard`), and structured `IF-ADDED` procedural triggers in `frames.py` (plus explicit CSP constraints in Module IV for appliance/channel configuration).

---

## 3. Cyc & Google Knowledge Graph (1984–Present — Commonsense & Web-Scale Ontologies)
- **Purpose:** Represent broad commonsense and encyclopedic world knowledge—entities, categories, physical composition, events, time, and beliefs—so software can reason across domains.
- **Knowledge Representation Used:**
  - **Cyc:** Expressive First-Order / Higher-Order Logic assertions (`CycL`), microtheories (contexts), and an **upper ontology** (`Thing -> Stuff / Individual`, events, agents).
  - **Google Knowledge Graph:** Typed semantic entity-relation graph (`schema.org` / RDF-like triples) linking people, places, organizations, and attributes.
- **Strengths:**
  - Rich ontological distinctions (countable objects vs. substances, `PartOf` transitivity, disjoint partitions, default inheritance) prevent absurd category errors.
  - Powers disambiguation, semantic search, and structured entity lookups.
- **Limitations:**
  - Cyc faced immense manual curation cost and slow general theorem proving at scale; large knowledge graphs can become stale or incomplete without automated extraction.
- **What HomeMind Borrows:**
  - A clean smart-home upper ontology (`homeai/m06_knowledge/ontology.py`) separating `PhysicalObject` (`CountableObject` vs `Substance`), `Event`, `Agent`, `Place`, `Measurement`, and `MentalBelief`, plus `PartOf` device-room-house queries and frame inheritance (`frames.py`).

---

## 4. Rule-Based Smart-Home Automation (Home Assistant / OpenHAB)
- **Purpose:** Automate lighting, HVAC, locks, and alerts inside real homes using local `Trigger -> Condition -> Action` automations.
- **Knowledge Representation Used:** Event-condition-action (ECA) YAML rules and state machines over device/entity registries (e.g. `light.living_room`, `binary_sensor.motion`).
- **Strengths:**
  - Local-first privacy, deterministic execution, clean abstraction over heterogeneous IoT hardware via entity adapters.
- **Limitations:**
  - Pure ECA rules lack conflict resolution, probabilistic reasoning under noisy sensors, multi-step planning, and long-horizon cost optimization—users often hit contradictory automations ("motion turns light on, bedtime turns it off").
- **What HomeMind Borrows & Improves:**
  - Clean `DeviceAdapter` separation (`homeai/simulator/adapter.py`) and YAML house/device configs (`configs/`), augmented with formal **Safety Supervisor FOL proofs** (Module V), **Event Calculus timelines** (`event_calculus.py`), **HTN/POP planning** (Module VII), **Bayesian sensor fusion** (Module VIII), and **learned habits/RL** (Module IX).
