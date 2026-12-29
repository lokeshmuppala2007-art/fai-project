"""Verification tests for Streamlit UI modules, pages, and 5-minute guided demo mode."""

from pathlib import Path
import py_compile

from streamlit.testing.v1 import AppTest

from homeai.core.orchestrator import HomeMindOrchestrator
from homeai.ui.demo_mode import DEMO_STEPS, run_demo_step


def test_all_ui_files_compile_cleanly():
    ui_root = Path(__file__).resolve().parents[1] / "homeai" / "ui"
    py_files = [ui_root / "app.py", ui_root / "components.py", ui_root / "demo_mode.py"]
    pages_dir = ui_root / "pages"
    page_files = sorted(pages_dir.glob("*.py"))
    assert len(page_files) == 14
    for f in py_files + page_files:
        py_compile.compile(str(f), doraise=True)


def test_streamlit_app_and_pages_render_without_exception():
    ui_root = Path(__file__).resolve().parents[1] / "homeai" / "ui"
    shared_orch = HomeMindOrchestrator(seed=42)

    at_main = AppTest.from_file(str(ui_root / "app.py"), default_timeout=20)
    at_main.session_state["orch"] = shared_orch
    at_main.run()
    assert not at_main.exception, f"app.py failed: {at_main.exception}"

    for page_path in sorted((ui_root / "pages").glob("*.py")):
        at_page = AppTest.from_file(str(page_path), default_timeout=20)
        at_page.session_state["orch"] = shared_orch
        at_page.run()
        assert not at_page.exception, f"{page_path.name} failed: {at_page.exception}"


def test_guided_demo_mode_all_8_steps():
    orch = HomeMindOrchestrator(seed=42)
    assert len(DEMO_STEPS) == 8
    for idx in range(len(DEMO_STEPS)):
        out = run_demo_step(idx, orch)
        assert "title" in out and "module" in out
