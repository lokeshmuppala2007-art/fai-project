# HomeMind System Architecture

HomeMind is engineered as a single top-level **Learning Agent** (Modules I & IX) whose decision core integrates all ten modules of the Fundamentals of Artificial Intelligence syllabus.

```mermaid
flowchart TD
    User["User (Chat / Streamlit UI)"] --> LLM["LLM / Offline Parser Layer (homeai/llm/)"]
    LLM -->|"Validated HomeCommand (Allow-List)"| Orch["HomeMindOrchestrator (homeai/core/orchestrator.py)"]

    Orch --> Perc["Perception & Beliefs (M-VIII Bayesian Networks)"]
    Orch --> Search["Search & Optimization (M-II/III)"]
    Orch --> Games["Games & CSP Scheduler (M-IV)"]
    Orch --> Logic["KB, Ontology, Frames & Events (M-V/VI)"]
    Orch --> Plan["Routine Planners: HTN/POP/GraphPlan (M-VII)"]
    Orch --> Learn["Learning Suite: DT/NB/EM/k-NN/RL (M-IX)"]
    Orch --> Apps["Domain Packs (M-X)"]

    Perc & Search & Games & Logic & Plan & Learn & Apps -->|"CandidateAction[]"| Safety["Safety Supervisor (M-I & M-V FOL Rules)"]
    Safety -->|"APPROVE / CONFIRM / VETO"| Adapter["DeviceAdapter (homeai/simulator/adapter.py)"]
    Adapter --> Sim["SmartHomeSimulator (12x10 Grid, Sensors, Tariff)"]
    Safety --> Trace["ExplanationStore & AuditLog"]
    Trace -->|"Grounded NLG / Why?"| User
```

## Core Architectural Invariants
1. **Safety Mediation (C4):** Neither the LLM nor any learning policy can write directly to the simulator. Every `CandidateAction` passes through `SafetyPolicyGate` + `SafetySupervisor` (FOL rules) before `DeviceAdapter.execute_action`.
2. **Offline Parity (Rule 5):** `offline_parser.py` and template NLG mirror `CommandParser` and `GroundedExplainer` seamlessly when no API key or internet is present.
3. **Explainability (C5):** Every decision creates a `ReasoningTrace` with module tags, techniques, probabilities/proofs, and an append-only `AuditEntry`.
4. **Hardware Abstraction (C3):** `DeviceAdapter` decouples simulation from potential Home Assistant / MQTT adapters.
