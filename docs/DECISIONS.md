# HomeMind Design & Implementation Decisions

This document records engineering decisions made where the specification allowed choices, following Rule 6 ("choose the simplest option that satisfies the syllabus topic").

| ID | Topic | Decision | Rationale |
|----|-------|----------|-----------|
| D01 | Repository Root | Place `homeai/`, `configs/`, `tests/`, `notebooks/`, `docs/` directly under the active workspace root (`FAI_Project/`). | Keeps imports (`import homeai`) and `pytest` paths clean without an extra nested folder. |
| D02 | Floor Plan Layout | 12x10 grid (`configs/house_layout.yaml`) partitioning all 120 cells cleanly across 7 named rooms, 7 doors, 3 exits, walls, and furniture obstacles, with per-room traversal costs (`floor_cost`). | Provides multiple paths (loop via Living-Kitchen-Hallway) so blocked evacuation demos and UCS vs BFS cost differences are clearly visible. |
| D03 | Tariff & Currency | Use INR (`Rs.`) in `configs/tariff.yaml` with 3 TOU bands (Off-peak `4.0`, Normal `7.0`, Peak `11.0` Rs/kWh) and 4.5 kW grid load limit. | Aligns with the Governance pack's India DPDP Act context and avoids markdown/KaTeX `$` math conflicts in prose. |
| D04 | Graph Visualization | Use `networkx` + `matplotlib` + DOT/ASCII text exports rather than requiring a native system Graphviz `dot` binary on PATH. | Ensures zero external OS binary dependencies on Windows/Colab/Core-i3 laptops. |
| D05 | UI Page Architecture | Implement Streamlit multi-page navigation via `homeai/ui/app.py` and `homeai/ui/pages/01_...`..`14_...`. | Standard Streamlit convention; every page shares simulation state in `st.session_state` and displays "Powered by Module X" badges. |
| D06 | LLM Default & Offline Mode | Default `HOMEMIND_LLM_PROVIDER=offline` when no API key is configured; support Gemini (`langchain-google-genai`) and OpenAI (`langchain-openai`) behind `llm_client.py` with backoff, rate-limit handling, and schema validation. | Guarantees 100% offline testability, reproducibility, and zero-key startup. |
| D07 | `sklearn.tree` Optional Baseline Guard | Guard `from sklearn.tree import DecisionTreeClassifier` inside `try/except ImportError` in `tests/test_m09.py`, while cross-checking `sklearn.metrics` directly. | Host Windows Application Control blocks `sklearn/svm/_libsvm.pyd` DLL; production Decision Tree is 100% from-scratch NumPy/Python per Constraint C2. |
