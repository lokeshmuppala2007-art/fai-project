"""
Module I (Introduction to AI) - AI Landscape, Types of AI, Subfields & Recent Advancements.

Implements:
  (a) Syllabus Module I: Definition of AI, AI applications in various industries, Different
      Types of AI, Subfields of AI, and Recent Advancements in AI.
  (b) Plain idea: Maps every component of HomeMind to its AI subfield and clarifies that HomeMind
      is Narrow (Weak) AI using Limited Memory / Reactive rules—contrasting it conceptually with
      General AI (AGI) and Super AI (ASI), and explaining the role of modern LLMs/LangChain.
  (c) Complexity: O(N) structured metadata lookup over N mapped components.
"""

from __future__ import annotations

AI_DEFINITION = (
    "Artificial Intelligence (AI) is the study and engineering of rational agents that perceive "
    "their environment through sensors, reason or learn over internal representations, and act "
    "through actuators to maximize expected performance."
)

TYPES_OF_AI: list[dict[str, str]] = [
    {
        "Category": "Capability — Narrow (Weak) AI",
        "Description": "Designed and optimized for specific tasks (home automation, search, diagnosis).",
        "HomeMind Status": "YES — HomeMind is strictly Narrow AI.",
    },
    {
        "Category": "Capability — General AI (AGI)",
        "Description": "Hypothetical AI matching human cognitive flexibility across any domain.",
        "HomeMind Status": "Conceptual reference only (not implemented).",
    },
    {
        "Category": "Capability — Super AI (ASI)",
        "Description": "Hypothetical intellect exceeding human capability across all fields.",
        "HomeMind Status": "Conceptual reference only (not implemented).",
    },
    {
        "Category": "Functionality — Reactive Machines",
        "Description": "Responds directly to current inputs without memory.",
        "HomeMind Status": "SimpleReflexAgent & Safety Reflexes (Module I).",
    },
    {
        "Category": "Functionality — Limited Memory",
        "Description": "Uses recent sensor history, Bayesian beliefs, and learned models.",
        "HomeMind Status": "Model-based, Bayesian Networks, and ML/RL modules (Modules I, VIII, IX).",
    },
    {
        "Category": "Functionality — Theory of Mind / Self-Aware",
        "Description": "Human-level social emotion understanding / conscious self-awareness.",
        "HomeMind Status": "Not achieved; HomeMind models user preferences via explicit beliefs & utilities.",
    },
]

HOMEMIND_AI_MAP: list[dict[str, str]] = [
    {
        "Component": "Safety & Reflex Agents (Module I)",
        "AI Subfield": "Intelligent Agents & Ethics",
        "AI Type": "Narrow AI (Reactive / Limited Memory)",
        "Role in HomeMind": "Top-level architecture, PEAS, fairness & safety gate",
    },
    {
        "Component": "Robot & Evacuation Routing (Modules II & III)",
        "AI Subfield": "Search & Optimization",
        "AI Type": "Narrow AI",
        "Role in HomeMind": "BFS/DFS/UCS/IDDFS/A*/Hill-Climbing/Beam path & schedule search",
    },
    {
        "Component": "Game Night & Appliance CSP (Module IV)",
        "AI Subfield": "Adversarial Search & Constraint Satisfaction",
        "AI Type": "Narrow AI",
        "Role in HomeMind": "Minimax/Alpha-Beta/MCTS games & TOU appliance scheduling",
    },
    {
        "Component": "Safety Supervisor & KB (Modules V & VI)",
        "AI Subfield": "Knowledge Representation & Logic Reasoning",
        "AI Type": "Narrow AI",
        "Role in HomeMind": "PL/FOL rules, Wumpus explorer, frames, ontology, event calculus",
    },
    {
        "Component": "Routine Planner (Module VII)",
        "AI Subfield": "Automated Planning",
        "AI Type": "Narrow AI",
        "Role in HomeMind": "STRIPS, GraphPlan, POP, HTN plans & failure replanning",
    },
    {
        "Component": "Occupancy & Hazard Estimator (Module VIII)",
        "AI Subfield": "Uncertainty & Probabilistic Reasoning",
        "AI Type": "Narrow AI (Limited Memory)",
        "Role in HomeMind": "Bayesian networks, Noisy-OR, exact & sampling inference, EU",
    },
    {
        "Component": "Habit Learner & RL Thermostat (Module IX)",
        "AI Subfield": "Machine Learning & Reinforcement Learning",
        "AI Type": "Narrow AI (Limited Memory)",
        "Role in HomeMind": "Decision trees, Naive Bayes/MLE, EM, k-NN, Q-learning/SARSA",
    },
    {
        "Component": "LangChain NLP Layer (Cross-cutting)",
        "AI Subfield": "Natural Language Processing & Generative AI",
        "AI Type": "Narrow AI (Pre-trained Foundation Model)",
        "Role in HomeMind": "Optional LLM intent parsing & grounded trace explanation",
    },
]

INDUSTRY_APPLICATIONS: list[dict[str, str]] = [
    {"Industry": "Smart Homes & IoT", "Example": "Adaptive HVAC, hazard prevention, energy tariff scheduling"},
    {"Industry": "Healthcare", "Example": "Elderly fall detection, triage escalation, vitals monitoring (Module X)"},
    {"Industry": "Finance", "Example": "Energy/bill forecasting, algorithmic budgeting, risk scoring (Module X)"},
    {"Industry": "Agriculture", "Example": "Weather-aware smart irrigation & crop ontology (Module X)"},
    {"Industry": "Governance & Smart Cities", "Example": "Safety code auditing, DPDP privacy compliance, grid DR fairness (Module X)"},
]

RECENT_ADVANCEMENTS: list[dict[str, str]] = [
    {
        "Advancement": "Large Language Models (LLMs)",
        "Used in HomeMind": "Optional Gemini/OpenAI chat understanding & trace verbalization",
        "Guardrail": "Cannot actuate devices directly; bounded by Pydantic allow-list & Safety Supervisor",
    },
    {
        "Advancement": "Tool-Calling Agents & LangChain",
        "Used in HomeMind": "Structured function calling into syllabus modules (search, CSP, BN, planner)",
        "Guardrail": "Every tool returns grounded ReasoningTrace; offline parser replaces LLM seamlessly",
    },
    {
        "Advancement": "Generative AI",
        "Used in HomeMind": "Natural explanations grounded strictly in trace facts",
        "Guardrail": "Hallucination guard verifies schema and rejects unverified facts",
    },
]
