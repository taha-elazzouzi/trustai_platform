"""Shared dashboard helpers: service access, formatting, plotting wrappers."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("TRUSTAI_ROOT", Path(__file__).resolve().parents[1]))
for p in (ROOT / "src", Path(__file__).resolve().parents[1] / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st  # noqa: E402

from trustai.service import ModelNotReady, TrustService  # noqa: E402

ICON = {"PASS": "🟢", "WARN": "🟡", "FAIL": "🔴", "N/A": "⚪"}
C_BASE, C_PROT, C_NEUTRAL = "#E4572E", "#17A398", "#7A8B99"


@st.cache_resource(show_spinner="Loading TrustAI service...")
def get_service() -> TrustService:
    return TrustService(ROOT)


def require_model(svc: TrustService):
    """Stop the page with a helpful message if no production model exists yet."""
    try:
        return svc.detector
    except ModelNotReady as exc:
        st.warning(f"{exc}")
        try:
            st.page_link("pages/overview.py", label="See pipeline status on the Overview page", icon="📋")
        except Exception:                    # page not registered (e.g. script run standalone)
            pass
        st.stop()


def pct(v, nd=1) -> str:
    return "n/a" if v is None else f"{v * 100:.{nd}f}%"


def num(v, nd=1) -> str:
    return "n/a" if v is None else f"{v:,.{nd}f}"


def plot(fig, key=None):
    fig.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=40, b=10))
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:                       # older Streamlit
        st.plotly_chart(fig, use_container_width=True, key=key)


def table(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def provenance_banner(svc: TrustService):
    meta = svc.datasets_info().get("downloaded")
    if meta and meta.get("synthetic"):
        st.error("SYNTHETIC smoke-test data is loaded. Nothing shown here is a project result. "
                 "Delete data/ and models/ and run the real pipeline.")
