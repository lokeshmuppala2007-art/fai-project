# HomeMind - AI Home Automation Assistant

**Course:** Fundamentals of Artificial Intelligence (B.Tech CSE, Year II / Sem I)

HomeMind is an offline-capable, explainable smart-home intelligent agent whose entire decision-making core is implemented **from scratch** in Python + NumPy across all ten modules of the Fundamentals of AI syllabus. An optional LangChain/LLM natural-language layer parses user chat into validated `HomeCommand` schemas and verbalizes grounded reasoning traces, while an immutable **Safety Supervisor** enforces ethics and confirmation gates before any device actuation.

## Quick Start (< 10 Steps)

1. **Clone / open** the repository folder (`FAI_Project` / `homemind`).
2. **Create a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/Mac: source .venv/bin/activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Configure environment (optional — offline mode needs zero keys):**
   ```bash
   cp .env.example .env
   ```
5. **Run the full test suite (verifies Modules I–X + Scenarios A–E offline):**
   ```bash
   pytest
   ```
6. **Launch the 14-page Streamlit Web App** (or run `./run.sh` / `run.bat`):
   ```bash
   streamlit run homeai/ui/app.py
   ```
7. **Explore the 10 Weekly Lab Notebooks** (`notebooks/week01_*.ipynb` .. `week10_*.ipynb`) in Jupyter or Google Colab.

## Repository Map

- `configs/` — YAML definitions for the 12x10 floor plan, 26 smart devices, TOU electricity tariffs, and household routines.
- `homeai/core/` — `types.py`, `config.py`, `explanation.py`, `audit_log.py`, `agent_core.py`, and cross-module `orchestrator.py`.
- `homeai/simulator/` — Gym-like `SmartHomeSimulator`, thermal/weather physics, stochastic occupants, noisy sensors, hazard events, and `DeviceAdapter`.
- `homeai/llm/` — `LLMClient` (Gemini/OpenAI/Offline with 429 exponential backoff & caching), `offline_parser.py`, `command_parser.py`, `nlg.py`, and LangChain `tools.py`.
- `homeai/m01_agents/` .. `homeai/m10_applications/` — From-scratch implementations of all 10 syllabus modules & 4 real-world domain packs.
- `homeai/data/` — Deterministic dataset generator (`generate_dataset.py`), sample CSVs, and pre-trained `learning_suite.pkl` artifacts.
- `homeai/ui/` — 14-page Streamlit app including an interactive **8-step 5-Minute Guided Demo Mode** (Page 14).
- `notebooks/` — 10 self-contained weekly lab notebooks tested top-to-bottom offline.
- `docs/` — [ARCHITECTURE.md](docs/ARCHITECTURE.md), [SYLLABUS_TRACEABILITY.md](docs/SYLLABUS_TRACEABILITY.md), [ETHICS.md](docs/ETHICS.md), [EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md), [VIVA_NOTES.md](docs/VIVA_NOTES.md), [DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md), [DECISIONS.md](docs/DECISIONS.md), and [docs/case_studies/](docs/case_studies/).
