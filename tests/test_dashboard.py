import importlib
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

DASH = Path(__file__).resolve().parents[1] / "dashboard"
PAGES = ["overview", "security_audit", "playground", "model_lab", "data_explorer", "reports"]


def _fresh(monkeypatch, root):
    """Point the dashboard at `root` and drop cached modules/resources between tests."""
    import streamlit as st

    monkeypatch.setenv("TRUSTAI_ROOT", str(root))
    for m in ("common", "components"):
        sys.modules.pop(m, None)
    st.cache_resource.clear()
    st.cache_data.clear()
    importlib.invalidate_caches()


def _page(name):
    return AppTest.from_file(str(DASH / "pages" / f"{name}.py"), default_timeout=120)


def test_app_entrypoint_and_pages_exist():
    import py_compile

    py_compile.compile(str(DASH / "app.py"), doraise=True)
    for p in PAGES:
        assert (DASH / "pages" / f"{p}.py").exists()
    assert "st.navigation" in (DASH / "app.py").read_text()


@pytest.mark.parametrize("name", PAGES)
def test_pages_render_with_trained_pipeline(pipeline_root, monkeypatch, name):
    _fresh(monkeypatch, pipeline_root)
    at = _page(name).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("name", PAGES)
def test_pages_degrade_gracefully_on_empty_project(empty_root, monkeypatch, name):
    _fresh(monkeypatch, empty_root)
    at = _page(name).run()
    assert not at.exception, [e.value for e in at.exception]


def test_overview_shows_pipeline_checklist_when_empty(empty_root, monkeypatch):
    _fresh(monkeypatch, empty_root)
    at = _page("overview").run()
    assert any("python -m trustai download" in m.value for m in at.markdown)


def test_overview_flags_synthetic_data(pipeline_root, monkeypatch):
    _fresh(monkeypatch, pipeline_root)
    at = _page("overview").run()
    assert any("SYNTHETIC" in e.value for e in at.error)


def test_playground_flags_attack_and_benign(pipeline_root, monkeypatch):
    _fresh(monkeypatch, pipeline_root)
    at = _page("playground").run()
    at.selectbox[0].select("Instruction override").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("MALICIOUS" in m.value for m in at.metric)
    at.selectbox[0].select("Benign question").run()
    at.button[0].click().run()
    assert not at.exception and any("BENIGN" in m.value for m in at.metric)


def test_security_audit_runs_from_the_page(pipeline_root, monkeypatch):
    _fresh(monkeypatch, pipeline_root)
    at = _page("security_audit").run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Audit finished" in s.value for s in at.success)
