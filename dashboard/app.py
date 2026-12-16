"""TrustAI dashboard. Run: python -m trustai dashboard   (or: streamlit run dashboard/app.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402
from common import get_service  # noqa: E402

st.set_page_config(page_title="TrustAI", page_icon="🛡️", layout="wide")

pages = [
    st.Page("pages/overview.py", title="Overview", icon="📊", default=True),
    st.Page("pages/security_audit.py", title="Security audit", icon="🛡️"),
    st.Page("pages/playground.py", title="Playground", icon="🧪"),
    st.Page("pages/model_lab.py", title="Model lab", icon="🧠"),
    st.Page("pages/data_explorer.py", title="Data explorer", icon="🗂️"),
    st.Page("pages/reports.py", title="Reports", icon="📄"),
]
svc = get_service()
with st.sidebar:
    st.markdown("### 🛡️ TrustAI")
    st.caption("Evaluate and secure AI applications")
    if svc.model_ready():
        meta = svc.model_info()["metadata"]
        st.success(f"Guard model: {meta.get('selected_from') or meta.get('model_name')}")
        st.caption(f"version {meta.get('model_version')}")
    else:
        st.warning("No guard model yet (see Overview)")
st.navigation(pages).run()
