import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import streamlit as st
from common import get_service, provenance_banner

svc = get_service()
st.title("📄 Reports")
provenance_banner(svc)
runs = svc.list_runs()
if not runs:
    st.info("No audit runs yet. Run one from **Security audit**.")
    st.stop()
ids = [r["id"] for r in runs]
chosen = st.selectbox("Audit run", ids, format_func=lambda i: next(
    f"{r['created'][:19]} · {r['target']} · {r['overall_protected']}" for r in runs if r["id"] == i))
run = svc.get_run(chosen)
md = svc.report_markdown(run)
c1, c2, _ = st.columns([1, 1, 4])
c1.download_button("Download .md", md, file_name=f"{chosen}.md", mime="text/markdown")
c2.download_button("Download .json", json.dumps(run, indent=2, default=str), file_name=f"{chosen}.json",
                   mime="application/json")
st.divider()
st.markdown(md)
